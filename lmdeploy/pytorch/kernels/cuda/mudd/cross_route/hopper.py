# Copyright (c) OpenMMLab. All rights reserved.
"""BF16 Cross-MUDD for Hopper.

The complete operator (router scoring, per-source RMS, four-way mix, output RMS
and gated residual writeback) runs in one CuTe kernel for row-aligned inputs and large indexed prefill. Two CTA
layouts serve those calls:

  * ``_make_cross_role``  - one CTA per (row, role).  The router is recomputed
    per role so the four role CTAs of a row are independent; this is the
    latency-optimal layout while ``4 * M`` CTAs still fit one resident wave.
  * ``_make_cross``       - one CTA per row owning all four roles, used for
    larger row counts where duplicated routers would cost throughput.

Indexed prefill with a small source bank uses a tiled W1 projection, source-bank
RMS reuse, and one mixing CTA per text row.

Reference rounding chain (all FP32 unless noted): ``bf16(x * inv_rms * (w+1))``
-> W1 -> bf16 -> GELU -> bf16 -> W2 -> bf16 -> + static logits -> FP32 softmax
over sources -> mix of the S source rows scaled by ``inv_rms(source) * (w+1)``
on a per-role probability -> FP32 RMS -> ``residual + tanh(gate) * norm`` -> bf16.
Sources may be gathered through ``source_rows`` (int64 read as int32 low words)
and every tensor carries a compile-time row stride.
"""
from __future__ import annotations

import functools
import operator

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
import triton
import triton.language as tl
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass.cute.runtime import make_ptr
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language import BlockedLayout, SliceLayout
from triton.experimental.gluon.language.extra import libdevice as gl_libdevice

D = 4096
EPS = 1e-6
GC = 0.7071067811865476
_ADD = operator.add
_COMPILED = {}


def _make_cross_role(S, threads=512, indexed=False, shared=False, strides=None,
                     offload_source_rms=False, fast_softmax=False,
                     reuse_softmax_reciprocal=False, stage_residual=False,
                     prefetch_residual=False, transpose_w1=False, compact_router=False):
    """One CTA per (row, role): router recomputed, one mix / RMS / writeback.

    The four role CTAs of a row never communicate, so one launch covers the whole
    operator while each CTA only runs a quarter of the per-row output work.

    For S=3 the per-thread W1 partial sums are transposed through shared memory
    once, and one warp reduces one output channel.  That replaces 16 warp
    butterflies per channel: SASS SHFL 100->45 and FADD 130->72 (independent) /
    127->72 (shared); registers 64 (independent, unchanged) and 64->78 (shared),
    no spills.  Worth ~+2% on the role-split rows; it changes only the FP32
    summation order. The row-aligned M32/S5 paths also use the transpose,
    with four warps reducing two channels each.
    """
    R = 4
    vec = 8 if threads <= 512 else 4
    nvec = D // (threads * vec)
    warps = threads // 32
    W = S * R
    assert W % 4 == 0
    nslots = S + W + 1
    # Preserve the independent path's compact score and probability buffers.
    compact_w1 = transpose_w1 and stage_residual
    pair_w1 = compact_w1 or (transpose_w1 and shared)
    first_source_warp = W - warps if compact_w1 else 1
    red_smem = S == 3 or (transpose_w1 and not compact_w1)
    transpose_partials = red_smem or compact_w1
    # One role CTA only consumes its own five W2 rows and static scores.
    w2_scores = S if compact_w1 else W
    fast_softmax = fast_softmax or (offload_source_rms and shared)
    if red_smem:
        smem_bytes = (4 * warps * nslots + 4 * warps * W + 8 * warps * S
                      + 4 * W * w2_scores + 4 * w2_scores + 4096)
        smem_bytes += 1024
    else:
        smem_bytes = 4 * warps * nslots + 4 * W + 4 * S + 4 * S + 4 * W * w2_scores + 4 * w2_scores + 1024
    if transpose_partials:
        smem_bytes += 4 * threads * (W + 1)
    if compact_w1:
        smem_bytes += 4 * W
    if stage_residual:
        smem_bytes += 2 * D

    @cute.kernel
    def kernel(mCur: cute.Tensor, mInv: cute.Tensor, mGr: cute.Tensor, mW1: cute.Tensor,
               mW2: cute.Tensor, mSt: cute.Tensor,
               mS0: cute.Tensor, mS1: cute.Tensor, mS2: cute.Tensor, mS3: cute.Tensor,
               mS4: cute.Tensor,
               mT0: cute.Tensor, mT1: cute.Tensor, mT2: cute.Tensor, mT3: cute.Tensor,
               mSG: cute.Tensor, mPG: cute.Tensor, mGate: cute.Tensor, mRows: cute.Tensor,
               mO0: cute.Tensor, mO1: cute.Tensor, mO2: cute.Tensor, mO3: cute.Tensor,
               M: Int32, view: cute.Layout, tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        role = bid % R
        row = bid // R
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((warps, nslots)),
                                    byte_alignment=4)
        if cutlass.const_expr(red_smem):
            if cutlass.const_expr(compact_router):
                # 三来源独立残差：让相邻投影通道在共享内存中相邻。生产与读取 sH[0,c] 时避免这些通道挤到同一 bank。
                h_layout = cute.make_layout((warps, W), stride=(W, 1))
                score_layout = cute.make_layout((warps, S), stride=(S, 1))
            else:
                h_layout = cute.make_layout((warps, W))
                score_layout = cute.make_layout((warps, S))
            sH = smem.allocate_tensor(Float32, h_layout, byte_alignment=4)
            sScore = smem.allocate_tensor(Float32, score_layout, byte_alignment=4)
            sP = smem.allocate_tensor(Float32, cute.make_layout((warps, S)),
                                      byte_alignment=4)
            sInv = smem.allocate_tensor(Float32, cute.make_layout((S,)),
                                        byte_alignment=4)
        else:
            sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
            sScore = smem.allocate_tensor(Float32, cute.make_layout((S,)), byte_alignment=4)
            sP = smem.allocate_tensor(Float32, cute.make_layout((S,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * w2_scores,)), byte_alignment=4)
        sSt = smem.allocate_tensor(Float32, cute.make_layout((w2_scores,)), byte_alignment=4)
        if cutlass.const_expr(compact_w1):
            sW1 = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        if cutlass.const_expr(transpose_partials):
            sPart = smem.allocate_tensor(
                Float32, cute.make_layout((threads, W + 1)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)

        score_offset = Int32(0)
        if cutlass.const_expr(compact_w1):
            score_offset = role * S
        if tidx < W * w2_scores:
            sW2[tidx] = mW2[score_offset * W + tidx]
        if tidx < w2_scores:
            sSt[tidx] = mSt[score_offset + tidx]

        if cutlass.const_expr(indexed):
            srow = mRows[row]
        else:
            srow = row

        # Issue every per-row global load before consuming any of them, and pull
        # the first W1 chunk in with them: its latency overlaps the source RMS.
        tSc = thr.partition_S(cute.local_tile(mCur, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tSc)
        cute.copy(catom, tSc, frc)
        tSg = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom, tSg, frg)
        tS0 = thr.partition_S(cute.local_tile(mS0, tl_shape, (srow, 0)))
        fr0 = cute.make_fragment_like(tS0)
        cute.copy(catom, tS0, fr0)
        tS1 = thr.partition_S(cute.local_tile(mS1, tl_shape, (srow, 0)))
        fr1 = cute.make_fragment_like(tS1)
        cute.copy(catom, tS1, fr1)
        if cutlass.const_expr(S > 2):
            tS2 = thr.partition_S(cute.local_tile(mS2, tl_shape, (srow, 0)))
            fr2 = cute.make_fragment_like(tS2)
            cute.copy(catom, tS2, fr2)
        if cutlass.const_expr(S > 3):
            tS3 = thr.partition_S(cute.local_tile(mS3, tl_shape, (srow, 0)))
            fr3 = cute.make_fragment_like(tS3)
            cute.copy(catom, tS3, fr3)
        if cutlass.const_expr(S > 4):
            tS4 = thr.partition_S(cute.local_tile(mS4, tl_shape, (srow, 0)))
            fr4 = cute.make_fragment_like(tS4)
            cute.copy(catom, tS4, fr4)
        tp = thr.partition_S(cute.local_tile(mPG, tl_shape, (role, 0)))
        frp = cute.make_fragment_like(tp)
        cute.copy(catom, tp, frp)
        w1a = []
        for j in cutlass.range_constexpr(4):
            tSwa = thr.partition_S(cute.local_tile(mW1, tl_shape, (j, 0)))
            frwa = cute.make_fragment_like(tSwa)
            cute.copy(catom, tSwa, frwa)
            w1a.append(frwa)
        inv = mInv[row].to(Float32)

        xc = frc.load().to(Float32)
        nf = (xc * inv * frg.load().to(Float32)).to(BFloat16).to(Float32)
        x0 = fr0.load().to(Float32)
        sRed[warp, 0] = cute.arch.warp_reduction(
            (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                             reduction_profile=0), _ADD, threads_in_group=32)
        x1 = fr1.load().to(Float32)
        sRed[warp, 1] = cute.arch.warp_reduction(
            (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                             reduction_profile=0), _ADD, threads_in_group=32)
        x2 = Float32(0.0)
        x3 = Float32(0.0)
        x4 = Float32(0.0)
        if cutlass.const_expr(S > 2):
            x2 = fr2.load().to(Float32)
            sRed[warp, 2] = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0), _ADD, threads_in_group=32)
        if cutlass.const_expr(S > 3):
            x3 = fr3.load().to(Float32)
            sRed[warp, 3] = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0), _ADD, threads_in_group=32)
        if cutlass.const_expr(S > 4):
            x4 = fr4.load().to(Float32)
            sRed[warp, 4] = cute.arch.warp_reduction(
                (x4 * x4).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0), _ADD, threads_in_group=32)

        acc = [Float32(0.0)] * W
        for j in cutlass.range_constexpr(4):
            acc[j] = (nf * w1a[j].load().to(Float32)).reduce(
                cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0)
        for c0 in cutlass.range_constexpr(4, W, 4):
            frs = []
            for j in cutlass.range_constexpr(4):
                tSw = thr.partition_S(cute.local_tile(mW1, tl_shape, (c0 + j, 0)))
                frw = cute.make_fragment_like(tSw)
                cute.copy(catom, tSw, frw)
                frs.append(frw)
            for j in cutlass.range_constexpr(4):
                acc[c0 + j] = (nf * frs[j].load().to(Float32)).reduce(
                    cute.ReductionOp.ADD, init_val=Float32(0.0),
                    reduction_profile=0)
        if cutlass.const_expr(transpose_partials):
            # Transpose the per-thread partials through shared memory once ...
            for w in cutlass.range_constexpr(W):
                sPart[tidx, w] = acc[w]
            cute.arch.barrier()
            # Pair the two channels on the busiest four warps. Each channel
            # retains the sixteen-term accumulation order of the transpose.
            if cutlass.const_expr(pair_w1):
                if warp < W - warps:
                    lower = Float32(0.0)
                    upper = Float32(0.0)
                    for k in cutlass.range_constexpr(warps):
                        lower = lower + sPart[lane + 32 * k, warp]
                        upper = upper + sPart[lane + 32 * k, warp + warps]
                    lower = cute.arch.warp_reduction(lower, _ADD, threads_in_group=32)
                    upper = cute.arch.warp_reduction(upper, _ADD, threads_in_group=32)
                    if lane == 0:
                        if cutlass.const_expr(compact_w1):
                            sW1[warp] = lower
                            sW1[warp + warps] = upper
                        else:
                            sRed[0, S + warp] = lower
                            sRed[0, S + warp + warps] = upper
                else:
                    v = Float32(0.0)
                    for k in cutlass.range_constexpr(warps):
                        v = v + sPart[lane + 32 * k, warp]
                    v = cute.arch.warp_reduction(v, _ADD, threads_in_group=32)
                    if lane == 0:
                        if cutlass.const_expr(compact_w1):
                            sW1[warp] = v
                        else:
                            sRed[0, S + warp] = v
            else:
                for rep in cutlass.range_constexpr((W + warps - 1) // warps):
                    c = warp + rep * warps
                    if c < W:
                        v = Float32(0.0)
                        for k in cutlass.range_constexpr(warps):
                            v = v + sPart[lane + 32 * k, c]
                        v = cute.arch.warp_reduction(v, _ADD, threads_in_group=32)
                        if lane == 0:
                            if cutlass.const_expr(compact_router):
                                sH[0, c] = v
                            else:
                                sRed[0, S + c] = v
            cute.arch.barrier()
        else:
            for w in cutlass.range_constexpr(W):
                sRed[warp, S + w] = cute.arch.warp_reduction(
                    acc[w], _ADD, threads_in_group=32)
            cute.arch.barrier()

        if cutlass.const_expr(stage_residual):
            # Each warp commits its residual copy before taking on source work.
            sResidual = smem.allocate_tensor(
                BFloat16, cute.make_layout((1, D), stride=(D, 1)), byte_alignment=16)
            gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                         num_bits_per_copy=16 * vec)
            thra = cute.make_tiled_copy(gasync, view, tl_shape).get_slice(tidx)
            residuals = (mT0, mT1, mT2, mT3)
            for residual_role in cutlass.range_constexpr(R):
                if role == residual_role:
                    tr = cute.local_tile(residuals[residual_role], tl_shape, (row, 0))
                    cute.copy(gasync, thra.partition_S(tr), thra.partition_D(sResidual))
            # M32/S5 独立残差：先提交本路残差的异步搬运，再做来源归约与打分；直到写回前才等待这组复制完成。
            cute.arch.cp_async_commit_group()

        if cutlass.const_expr(compact_w1 and offload_source_rms):
            # Keep the inverse slots beyond the separately aligned residual tile.
            sInv = smem.allocate_tensor(Float32, cute.make_layout((S,)),
                                        byte_alignment=4)

        v = Float32(0.0)
        if cutlass.const_expr(offload_source_rms):
            # Reduce one source per warp while warp 0 computes the scores.
            # 一个 warp 负责一个来源的逆 RMS，warp 0 同时推进路由分数；两者都就绪后混合才读概率与归一化系数。
            if warp >= first_source_warp and warp < first_source_warp + S:
                source = warp - first_source_warp
                if lane < warps:
                    v = sRed[lane, source]
                source_inv = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
                    fastmath=True)
                if lane == 0:
                    sInv[source] = source_inv
        else:
            # source inverse RMS (every warp runs the identical tree)
            if lane < warps:
                v = sRed[lane, 0]
            inv0 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
                fastmath=True)
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 1]
            inv1 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
                fastmath=True)
            inv2 = Float32(0.0)
            inv3 = Float32(0.0)
            inv4 = Float32(0.0)
            if cutlass.const_expr(S > 2):
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, 2]
                inv2 = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
                    fastmath=True)
            if cutlass.const_expr(S > 3):
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, 3]
                inv3 = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
                    fastmath=True)
            if cutlass.const_expr(S > 4):
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, 4]
                inv4 = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
                    fastmath=True)

        # GELU tail, W2 row of this role, softmax: warp 0 only
        if warp == 0:
            if lane < W:
                if cutlass.const_expr(compact_w1):
                    v = sW1[lane]
                elif cutlass.const_expr(compact_router):
                    # The GELU lane owns this slot and overwrites its W1 sum.
                    v = sH[0, lane]
                elif cutlass.const_expr(red_smem):
                    v = sRed[0, S + lane]
                else:
                    v = Float32(0.0)
                    for ww in cutlass.range_constexpr(warps):
                        v = v + sRed[ww, S + lane]
                h1 = v.to(BFloat16).to(Float32)
                g = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * GC))).to(
                    BFloat16).to(Float32)
                if cutlass.const_expr(red_smem):
                    sH[0, lane] = g
                else:
                    sH[lane] = g
            cute.arch.sync_warp()
            if cutlass.const_expr(red_smem):
                if lane < S:
                    acc2 = Float32(0.0)
                    for j in cutlass.range_constexpr(W):
                        acc2 = acc2 + sH[0, j] * sW2[(role * S + lane) * W + j]
                    sScore[0, lane] = acc2.to(BFloat16).to(Float32) + sSt[
                        role * S + lane]
            else:
                if lane < S:
                    score = role * S + lane
                    if cutlass.const_expr(compact_w1):
                        score = lane
                    acc2 = Float32(0.0)
                    for j in cutlass.range_constexpr(W):
                        acc2 = acc2 + sH[j] * sW2[score * W + j]
                    sScore[lane] = acc2.to(BFloat16).to(Float32) + sSt[score]
            cute.arch.sync_warp()
            if lane == 0:
                if cutlass.const_expr(red_smem):
                    mx = sScore[0, 0]
                    for sq in cutlass.range_constexpr(1, S):
                        mx = cutlass.max(mx, sScore[0, sq])
                    tot = Float32(0.0)
                    for sq in cutlass.range_constexpr(S):
                        tot = tot + cute.math.exp(
                            sScore[0, sq] - mx, fastmath=fast_softmax)
                    if cutlass.const_expr(fast_softmax or reuse_softmax_reciprocal):
                        # Max shifting bounds the denominator to [1, S] for finite scores.
                        # 共用一次分母倒数，把每个来源的除法改成乘法；这个开关不改变减最大值的步骤。
                        inverse_tot = cute.arch.rcp_approx(tot)
                        for sq in cutlass.range_constexpr(S):
                            sP[0, sq] = cute.math.exp(
                                sScore[0, sq] - mx, fastmath=fast_softmax) * inverse_tot
                    else:
                        for sq in cutlass.range_constexpr(S):
                            sP[0, sq] = cute.math.exp(sScore[0, sq] - mx) / tot
                else:
                    mx = sScore[0]
                    for sq in cutlass.range_constexpr(1, S):
                        mx = cutlass.max(mx, sScore[sq])
                    tot = Float32(0.0)
                    for sq in cutlass.range_constexpr(S):
                        tot = tot + cute.math.exp(sScore[sq] - mx, fastmath=fast_softmax)
                    if cutlass.const_expr(reuse_softmax_reciprocal):
                        # Max shifting bounds the denominator to [1, S] for finite scores.
                        # 共用一次分母倒数，把每个来源的除法改成乘法；这个开关不改变减最大值的步骤。
                        inverse_tot = cute.arch.rcp_approx(tot)
                        for sq in cutlass.range_constexpr(S):
                            sP[sq] = cute.math.exp(
                                sScore[sq] - mx, fastmath=fast_softmax) * inverse_tot
                    else:
                        for sq in cutlass.range_constexpr(S):
                            sP[sq] = cute.math.exp(sScore[sq] - mx) / tot
        cute.arch.barrier()

        if cutlass.const_expr(offload_source_rms):
            # The score barrier also makes the source inverses visible.
            inv0 = sInv[0]
            inv1 = sInv[1]
            inv2 = sInv[2]
            if cutlass.const_expr(S == 5):
                inv3 = sInv[3]
                inv4 = sInv[4]

        if cutlass.const_expr(prefetch_residual):
            # Keep the selected residual packed while the mix and output RMS run.
            frr = cute.make_fragment_like(
                thr.partition_S(cute.local_tile(mT0, tl_shape, (row, 0))))
            if role == 0:
                tr0 = thr.partition_S(cute.local_tile(mT0, tl_shape, (row, 0)))
                cute.copy(catom, tr0, frr)
            if role == 1:
                tr1 = thr.partition_S(cute.local_tile(mT1, tl_shape, (row, 0)))
                cute.copy(catom, tr1, frr)
            if role == 2:
                tr2 = thr.partition_S(cute.local_tile(mT2, tl_shape, (row, 0)))
                cute.copy(catom, tr2, frr)
            if role == 3:
                tr3 = thr.partition_S(cute.local_tile(mT3, tl_shape, (row, 0)))
                cute.copy(catom, tr3, frr)

        if cutlass.const_expr(red_smem):
            m = x0 * (sP[0, 0] * inv0)
            m = m + x1 * (sP[0, 1] * inv1)
            m = m + x2 * (sP[0, 2] * inv2)
            if cutlass.const_expr(S > 3):
                m = m + x3 * (sP[0, 3] * inv3)
            if cutlass.const_expr(S > 4):
                m = m + x4 * (sP[0, 4] * inv4)
        else:
            m = x0 * (sP[0] * inv0)
            m = m + x1 * (sP[1] * inv1)
            if cutlass.const_expr(S > 2):
                m = m + x2 * (sP[2] * inv2)
            if cutlass.const_expr(S > 3):
                m = m + x3 * (sP[3] * inv3)
            if cutlass.const_expr(S > 4):
                m = m + x4 * (sP[4] * inv4)

        tSsg = thr.partition_S(cute.local_tile(mSG, tl_shape, (0, 0)))
        frsg = cute.make_fragment_like(tSsg)
        cute.copy(catom, tSsg, frsg)
        mm = m * frsg.load().to(Float32)
        sRed[warp, S + W] = cute.arch.warp_reduction(
            (mm * mm).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                             reduction_profile=0), _ADD, threads_in_group=32)
        if cutlass.const_expr(prefetch_residual):
            # Post gain scales the writeback, independently of its RMS.
            post_mix = mm * frp.load().to(Float32)
        cute.arch.barrier()
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S + W]
        io = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
            fastmath=True)

        gate = mGate[role]
        if cutlass.const_expr(shared or prefetch_residual or stage_residual):
            if cutlass.const_expr(shared):
                ys = (xc + gate * ((mm * io) * frp.load().to(Float32))).to(BFloat16)
            elif cutlass.const_expr(stage_residual):
                # Each thread consumes the same eight elements it copied.
                cute.arch.cp_async_wait_group(0)
                tr = thr.partition_S(sResidual)
                fr = cute.make_fragment_like(tr)
                cute.copy(catom, tr, fr)
                ys = (fr.load().to(Float32)
                      + gate * ((mm * io) * frp.load().to(Float32))).to(BFloat16)
            else:
                ys = (frr.load().to(Float32) + post_mix * (gate * io)).to(BFloat16)
            tos = thr.partition_D(cute.local_tile(mO0, tl_shape, (role * M + row, 0)))
            fros = cute.make_fragment_like(tos)
            fros.store(ys)
            cute.copy(catom, fros, tos)
        else:
            frr = cute.make_fragment_like(
                thr.partition_S(cute.local_tile(mT0, tl_shape, (row, 0))))
            if role == 0:
                tr0 = thr.partition_S(cute.local_tile(mT0, tl_shape, (row, 0)))
                cute.copy(catom, tr0, frr)
                y0 = (frr.load().to(Float32)
                      + gate * ((mm * io) * frp.load().to(Float32))).to(BFloat16)
                to0 = thr.partition_D(cute.local_tile(mO0, tl_shape, (row, 0)))
                fro0 = cute.make_fragment_like(to0)
                fro0.store(y0)
                cute.copy(catom, fro0, to0)
            if role == 1:
                tr1 = thr.partition_S(cute.local_tile(mT1, tl_shape, (row, 0)))
                cute.copy(catom, tr1, frr)
                y1 = (frr.load().to(Float32)
                      + gate * ((mm * io) * frp.load().to(Float32))).to(BFloat16)
                to1 = thr.partition_D(cute.local_tile(mO0, tl_shape, (M + row, 0)))
                fro1 = cute.make_fragment_like(to1)
                fro1.store(y1)
                cute.copy(catom, fro1, to1)
            if role == 2:
                tr2 = thr.partition_S(cute.local_tile(mT2, tl_shape, (row, 0)))
                cute.copy(catom, tr2, frr)
                y2 = (frr.load().to(Float32)
                      + gate * ((mm * io) * frp.load().to(Float32))).to(BFloat16)
                to2 = thr.partition_D(cute.local_tile(mO0, tl_shape, (2 * M + row, 0)))
                fro2 = cute.make_fragment_like(to2)
                fro2.store(y2)
                cute.copy(catom, fro2, to2)
            if role == 3:
                tr3 = thr.partition_S(cute.local_tile(mT3, tl_shape, (row, 0)))
                cute.copy(catom, tr3, frr)
                y3 = (frr.load().to(Float32)
                      + gate * ((mm * io) * frp.load().to(Float32))).to(BFloat16)
                to3 = thr.partition_D(cute.local_tile(mO0, tl_shape, (3 * M + row, 0)))
                fro3 = cute.make_fragment_like(to3)
                fro3.store(y3)
                cute.copy(catom, fro3, to3)

    @cute.jit
    def launch(curp: cute.Pointer, invp: cute.Pointer, grp: cute.Pointer,
               w1p: cute.Pointer, w2p: cute.Pointer, stp: cute.Pointer,
               s0p: cute.Pointer, s1p: cute.Pointer, s2p: cute.Pointer,
               s3p: cute.Pointer, s4p: cute.Pointer,
               t0p: cute.Pointer, t1p: cute.Pointer, t2p: cute.Pointer, t3p: cute.Pointer,
               sgp: cute.Pointer, pgp: cute.Pointer, gatep: cute.Pointer,
               rowsp: cute.Pointer, o0p: cute.Pointer, o1p: cute.Pointer,
               o2p: cute.Pointer, o3p: cute.Pointer,
               M: Int32, stream):
        cs, ss0, ss1, ss2, ss3, ss4, ts0, ts1, ts2, ts3 = strides
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, D)
        mCur = cute.make_tensor(curp, cute.make_layout((M, D), stride=(cs, 1)))
        mInv = cute.make_tensor(invp, cute.make_layout((M,), stride=(1,)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, D), stride=(D, 1)))
        mW1 = cute.make_tensor(w1p, cute.make_layout((W, D), stride=(D, 1)))
        mW2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        mSt = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        mS0 = cute.make_tensor(s0p, cute.make_layout((M, D), stride=(ss0, 1)))
        mS1 = cute.make_tensor(s1p, cute.make_layout((M, D), stride=(ss1, 1)))
        mS2 = cute.make_tensor(s2p, cute.make_layout((M, D), stride=(ss2, 1)))
        mS3 = cute.make_tensor(s3p, cute.make_layout((M, D), stride=(ss3, 1)))
        mS4 = cute.make_tensor(s4p, cute.make_layout((M, D), stride=(ss4, 1)))
        mT0 = cute.make_tensor(t0p, cute.make_layout((M, D), stride=(ts0, 1)))
        mT1 = cute.make_tensor(t1p, cute.make_layout((M, D), stride=(ts1, 1)))
        mT2 = cute.make_tensor(t2p, cute.make_layout((M, D), stride=(ts2, 1)))
        mT3 = cute.make_tensor(t3p, cute.make_layout((M, D), stride=(ts3, 1)))
        mSG = cute.make_tensor(sgp, cute.make_layout((1, D), stride=(D, 1)))
        mPG = cute.make_tensor(pgp, cute.make_layout((R, D), stride=(D, 1)))
        mGate = cute.make_tensor(gatep, cute.make_layout((R,), stride=(1,)))
        mRows = cute.make_tensor(rowsp, cute.make_layout((M,), stride=(2,)))
        mO0 = cute.make_tensor(o0p, cute.make_layout((R * M, D), stride=(D, 1)))
        mO1 = cute.make_tensor(o1p, cute.make_layout((R * M, D), stride=(D, 1)))
        mO2 = cute.make_tensor(o2p, cute.make_layout((R * M, D), stride=(D, 1)))
        mO3 = cute.make_tensor(o3p, cute.make_layout((R * M, D), stride=(D, 1)))
        kernel(mCur, mInv, mGr, mW1, mW2, mSt, mS0, mS1, mS2, mS3, mS4,
               mT0, mT1, mT2, mT3, mSG, mPG, mGate, mRows,
               mO0, mO1, mO2, mO3, M, view, tl_shape).launch(
                   grid=[M * R, 1, 1], block=[threads, 1, 1], smem=smem_bytes,
                   stream=stream)

    return launch


def _make_cross(S, threads=512, indexed=False, shared=False, strides=None,
                staged=False):
    """One CTA per row owning all four roles (throughput layout for large M).

    ``staged`` keeps the S source rows in shared memory (cp.async) instead of
    registers and reloads them for the mix.  That costs a few reloads but drops
    the kernel from 86 to 64 registers, so two CTAs fit one SM; it is selected
    for indexed sources, where the gathered rows are the latency bottleneck.
    """
    R = 4
    vec = 8 if threads <= 512 else 4
    nvec = D // (threads * vec)
    warps = threads // 32
    W = S * R
    assert W % 4 == 0
    nslots = S + W + R
    smem_bytes = (4 * warps * nslots + 4 * W + 4 * W + 4 * W + 4 * W * W + 4 * W
                  + (S * D * 2 if staged else 0) + 2048)

    @cute.kernel
    def kernel(mCur: cute.Tensor, mInv: cute.Tensor, mGr: cute.Tensor, mW1: cute.Tensor,
               mW2: cute.Tensor, mSt: cute.Tensor,
               mS0: cute.Tensor, mS1: cute.Tensor, mS2: cute.Tensor, mS3: cute.Tensor,
               mS4: cute.Tensor,
               mT0: cute.Tensor, mT1: cute.Tensor, mT2: cute.Tensor, mT3: cute.Tensor,
               mSG: cute.Tensor, mPG: cute.Tensor, mGate: cute.Tensor, mRows: cute.Tensor,
               mO0: cute.Tensor, mO1: cute.Tensor, mO2: cute.Tensor, mO3: cute.Tensor,
               M: Int32, view: cute.Layout, tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((warps, nslots)),
                                    byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        sScore = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        sP = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        sSt = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        if cutlass.const_expr(staged):
            sSrc = smem.allocate_tensor(BFloat16,
                                        cute.make_layout((S, D), stride=(D, 1)),
                                        byte_alignment=16)
            gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                         num_bits_per_copy=16 * vec)
            tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
            thra = tiled_a.get_slice(tidx)

        if tidx < W * W:
            sW2[tidx] = mW2[tidx]
        if tidx < W:
            sSt[tidx] = mSt[tidx]

        if cutlass.const_expr(indexed):
            srow = mRows[row]
        else:
            srow = row

        tSc = thr.partition_S(cute.local_tile(mCur, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tSc)
        cute.copy(catom, tSc, frc)
        tSg = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom, tSg, frg)
        if cutlass.const_expr(staged):
            cute.copy(gasync,
                      thra.partition_S(cute.local_tile(mS0, tl_shape, (srow, 0))),
                      thra.partition_D(cute.local_tile(sSrc, tl_shape, (0, 0))))
            cute.copy(gasync,
                      thra.partition_S(cute.local_tile(mS1, tl_shape, (srow, 0))),
                      thra.partition_D(cute.local_tile(sSrc, tl_shape, (1, 0))))
            if cutlass.const_expr(S > 2):
                cute.copy(gasync,
                          thra.partition_S(cute.local_tile(mS2, tl_shape, (srow, 0))),
                          thra.partition_D(cute.local_tile(sSrc, tl_shape, (2, 0))))
            if cutlass.const_expr(S > 3):
                cute.copy(gasync,
                          thra.partition_S(cute.local_tile(mS3, tl_shape, (srow, 0))),
                          thra.partition_D(cute.local_tile(sSrc, tl_shape, (3, 0))))
            if cutlass.const_expr(S > 4):
                cute.copy(gasync,
                          thra.partition_S(cute.local_tile(mS4, tl_shape, (srow, 0))),
                          thra.partition_D(cute.local_tile(sSrc, tl_shape, (4, 0))))
            cute.arch.cp_async_commit_group()
        else:
            tS0 = thr.partition_S(cute.local_tile(mS0, tl_shape, (srow, 0)))
            fr0 = cute.make_fragment_like(tS0)
            cute.copy(catom, tS0, fr0)
            tS1 = thr.partition_S(cute.local_tile(mS1, tl_shape, (srow, 0)))
            fr1 = cute.make_fragment_like(tS1)
            cute.copy(catom, tS1, fr1)
            if cutlass.const_expr(S > 2):
                tS2 = thr.partition_S(cute.local_tile(mS2, tl_shape, (srow, 0)))
                fr2 = cute.make_fragment_like(tS2)
                cute.copy(catom, tS2, fr2)
            if cutlass.const_expr(S > 3):
                tS3 = thr.partition_S(cute.local_tile(mS3, tl_shape, (srow, 0)))
                fr3 = cute.make_fragment_like(tS3)
                cute.copy(catom, tS3, fr3)
            if cutlass.const_expr(S > 4):
                tS4 = thr.partition_S(cute.local_tile(mS4, tl_shape, (srow, 0)))
                fr4 = cute.make_fragment_like(tS4)
                cute.copy(catom, tS4, fr4)
        inv = mInv[row].to(Float32)

        xc = frc.load().to(Float32)
        nf = (xc * inv * frg.load().to(Float32)).to(BFloat16).to(Float32)
        if cutlass.const_expr(not staged):
            x0 = fr0.load().to(Float32)
            sRed[warp, 0] = cute.arch.warp_reduction(
                (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0), _ADD, threads_in_group=32)
            x1 = fr1.load().to(Float32)
            sRed[warp, 1] = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0), _ADD, threads_in_group=32)
            if cutlass.const_expr(S > 2):
                x2 = fr2.load().to(Float32)
                sRed[warp, 2] = cute.arch.warp_reduction(
                    (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0), _ADD, threads_in_group=32)
            if cutlass.const_expr(S > 3):
                x3 = fr3.load().to(Float32)
                sRed[warp, 3] = cute.arch.warp_reduction(
                    (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0), _ADD, threads_in_group=32)
            if cutlass.const_expr(S > 4):
                x4 = fr4.load().to(Float32)
                sRed[warp, 4] = cute.arch.warp_reduction(
                    (x4 * x4).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0), _ADD, threads_in_group=32)

        acc = [Float32(0.0)] * W
        for c0 in cutlass.range_constexpr(0, W, 4):
            frs = []
            for j in cutlass.range_constexpr(4):
                tSw = thr.partition_S(cute.local_tile(mW1, tl_shape, (c0 + j, 0)))
                frw = cute.make_fragment_like(tSw)
                cute.copy(catom, tSw, frw)
                frs.append(frw)
            for j in cutlass.range_constexpr(4):
                acc[c0 + j] = (nf * frs[j].load().to(Float32)).reduce(
                    cute.ReductionOp.ADD, init_val=Float32(0.0),
                    reduction_profile=0)
        for w in cutlass.range_constexpr(W):
            sRed[warp, S + w] = cute.arch.warp_reduction(
                acc[w], _ADD, threads_in_group=32)
        if cutlass.const_expr(staged):
            cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()
        if cutlass.const_expr(staged):
            fs0 = cute.make_fragment_like(
                thr.partition_S(cute.local_tile(sSrc, tl_shape, (0, 0))))
            cute.copy(catom,
                      thr.partition_S(cute.local_tile(sSrc, tl_shape, (0, 0))), fs0)
            x0 = fs0.load().to(Float32)
            sRed[warp, 0] = cute.arch.warp_reduction(
                (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0), _ADD, threads_in_group=32)
            fs1 = cute.make_fragment_like(
                thr.partition_S(cute.local_tile(sSrc, tl_shape, (1, 0))))
            cute.copy(catom,
                      thr.partition_S(cute.local_tile(sSrc, tl_shape, (1, 0))), fs1)
            x1 = fs1.load().to(Float32)
            sRed[warp, 1] = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0), _ADD, threads_in_group=32)
            if cutlass.const_expr(S > 2):
                fs2 = cute.make_fragment_like(
                    thr.partition_S(cute.local_tile(sSrc, tl_shape, (2, 0))))
                cute.copy(catom,
                          thr.partition_S(cute.local_tile(sSrc, tl_shape, (2, 0))),
                          fs2)
                x2 = fs2.load().to(Float32)
                sRed[warp, 2] = cute.arch.warp_reduction(
                    (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0), _ADD, threads_in_group=32)
            if cutlass.const_expr(S > 3):
                fs3 = cute.make_fragment_like(
                    thr.partition_S(cute.local_tile(sSrc, tl_shape, (3, 0))))
                cute.copy(catom,
                          thr.partition_S(cute.local_tile(sSrc, tl_shape, (3, 0))),
                          fs3)
                x3 = fs3.load().to(Float32)
                sRed[warp, 3] = cute.arch.warp_reduction(
                    (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0), _ADD, threads_in_group=32)
            if cutlass.const_expr(S > 4):
                fs4 = cute.make_fragment_like(
                    thr.partition_S(cute.local_tile(sSrc, tl_shape, (4, 0))))
                cute.copy(catom,
                          thr.partition_S(cute.local_tile(sSrc, tl_shape, (4, 0))),
                          fs4)
                x4 = fs4.load().to(Float32)
                sRed[warp, 4] = cute.arch.warp_reduction(
                    (x4 * x4).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0), _ADD, threads_in_group=32)
            cute.arch.barrier()

        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, 0]
        inv0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
            fastmath=True)
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, 1]
        inv1 = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
            fastmath=True)
        inv2 = Float32(0.0)
        inv3 = Float32(0.0)
        inv4 = Float32(0.0)
        if cutlass.const_expr(S > 2):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 2]
            inv2 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
                fastmath=True)
        if cutlass.const_expr(S > 3):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 3]
            inv3 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
                fastmath=True)
        if cutlass.const_expr(S > 4):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 4]
            inv4 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
                fastmath=True)

        if warp == 0:
            if lane < W:
                v = Float32(0.0)
                for ww in cutlass.range_constexpr(warps):
                    v = v + sRed[ww, S + lane]
                h1 = v.to(BFloat16).to(Float32)
                sH[lane] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * GC))).to(
                    BFloat16).to(Float32)
            cute.arch.sync_warp()
            if lane < W:
                acc2 = Float32(0.0)
                for j in cutlass.range_constexpr(W):
                    acc2 = acc2 + sH[j] * sW2[lane * W + j]
                sScore[lane] = acc2.to(BFloat16).to(Float32) + sSt[lane]
            cute.arch.sync_warp()
            if lane < R:
                mx = sScore[lane * S]
                for s in cutlass.range_constexpr(1, S):
                    mx = cutlass.max(mx, sScore[lane * S + s])
                tot = Float32(0.0)
                for s in cutlass.range_constexpr(S):
                    tot = tot + cute.math.exp(sScore[lane * S + s] - mx)
                for s in cutlass.range_constexpr(S):
                    sP[lane * S + s] = cute.math.exp(sScore[lane * S + s] - mx) / tot
        cute.arch.barrier()

        q00 = sP[0]
        q01 = sP[1]
        q02 = sP[2]
        q03 = Float32(0.0)
        q04 = Float32(0.0)
        q10 = sP[S]
        q11 = sP[S + 1]
        q12 = sP[S + 2]
        q13 = Float32(0.0)
        q14 = Float32(0.0)
        q20 = sP[2 * S]
        q21 = sP[2 * S + 1]
        q22 = sP[2 * S + 2]
        q23 = Float32(0.0)
        q24 = Float32(0.0)
        q30 = sP[3 * S]
        q31 = sP[3 * S + 1]
        q32 = sP[3 * S + 2]
        q33 = Float32(0.0)
        q34 = Float32(0.0)
        if cutlass.const_expr(S > 3):
            q03 = sP[3]
            q13 = sP[S + 3]
            q23 = sP[2 * S + 3]
            q33 = sP[3 * S + 3]
        if cutlass.const_expr(S > 4):
            q04 = sP[4]
            q14 = sP[S + 4]
            q24 = sP[2 * S + 4]
            q34 = sP[3 * S + 4]
        m0 = x0 * (q00 * inv0)
        m1 = x0 * (q10 * inv0)
        m2 = x0 * (q20 * inv0)
        m3 = x0 * (q30 * inv0)
        m0 = m0 + x1 * (q01 * inv1)
        m1 = m1 + x1 * (q11 * inv1)
        m2 = m2 + x1 * (q21 * inv1)
        m3 = m3 + x1 * (q31 * inv1)
        if cutlass.const_expr(S > 2):
            if cutlass.const_expr(staged):
                cute.copy(catom,
                          thr.partition_S(cute.local_tile(sSrc, tl_shape, (2, 0))),
                          fs2)
                x2 = fs2.load().to(Float32)
            m0 = m0 + x2 * (q02 * inv2)
            m1 = m1 + x2 * (q12 * inv2)
            m2 = m2 + x2 * (q22 * inv2)
            m3 = m3 + x2 * (q32 * inv2)
        if cutlass.const_expr(S > 3):
            if cutlass.const_expr(staged):
                cute.copy(catom,
                          thr.partition_S(cute.local_tile(sSrc, tl_shape, (3, 0))),
                          fs3)
                x3 = fs3.load().to(Float32)
            m0 = m0 + x3 * (q03 * inv3)
            m1 = m1 + x3 * (q13 * inv3)
            m2 = m2 + x3 * (q23 * inv3)
            m3 = m3 + x3 * (q33 * inv3)
        if cutlass.const_expr(S > 4):
            if cutlass.const_expr(staged):
                cute.copy(catom,
                          thr.partition_S(cute.local_tile(sSrc, tl_shape, (4, 0))),
                          fs4)
                x4 = fs4.load().to(Float32)
            m0 = m0 + x4 * (q04 * inv4)
            m1 = m1 + x4 * (q14 * inv4)
            m2 = m2 + x4 * (q24 * inv4)
            m3 = m3 + x4 * (q34 * inv4)

        tSsg = thr.partition_S(cute.local_tile(mSG, tl_shape, (0, 0)))
        frsg = cute.make_fragment_like(tSsg)
        cute.copy(catom, tSsg, frsg)
        gs = frsg.load().to(Float32)
        mm0 = m0 * gs
        mm1 = m1 * gs
        mm2 = m2 * gs
        mm3 = m3 * gs
        sRed[warp, S + W] = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0), _ADD, threads_in_group=32)
        sRed[warp, S + W + 1] = cute.arch.warp_reduction(
            (mm1 * mm1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0), _ADD, threads_in_group=32)
        sRed[warp, S + W + 2] = cute.arch.warp_reduction(
            (mm2 * mm2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0), _ADD, threads_in_group=32)
        sRed[warp, S + W + 3] = cute.arch.warp_reduction(
            (mm3 * mm3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0), _ADD, threads_in_group=32)
        cute.arch.barrier()
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S + W]
        io0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
            fastmath=True)
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S + W + 1]
        io1 = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
            fastmath=True)
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S + W + 2]
        io2 = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
            fastmath=True)
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S + W + 3]
        io3 = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _ADD, threads_in_group=32) / D + EPS,
            fastmath=True)

        res0 = xc
        res1 = xc
        res2 = xc
        res3 = xc
        if cutlass.const_expr(not shared):
            tr0 = thr.partition_S(cute.local_tile(mT0, tl_shape, (row, 0)))
            frr0 = cute.make_fragment_like(tr0)
            cute.copy(catom, tr0, frr0)
            res0 = frr0.load().to(Float32)
            tr1 = thr.partition_S(cute.local_tile(mT1, tl_shape, (row, 0)))
            frr1 = cute.make_fragment_like(tr1)
            cute.copy(catom, tr1, frr1)
            res1 = frr1.load().to(Float32)
            tr2 = thr.partition_S(cute.local_tile(mT2, tl_shape, (row, 0)))
            frr2 = cute.make_fragment_like(tr2)
            cute.copy(catom, tr2, frr2)
            res2 = frr2.load().to(Float32)
            tr3 = thr.partition_S(cute.local_tile(mT3, tl_shape, (row, 0)))
            frr3 = cute.make_fragment_like(tr3)
            cute.copy(catom, tr3, frr3)
            res3 = frr3.load().to(Float32)

        tp = thr.partition_S(cute.local_tile(mPG, tl_shape, (0, 0)))
        frp = cute.make_fragment_like(tp)
        cute.copy(catom, tp, frp)
        y = (res0 + mGate[0] * ((mm0 * io0) * frp.load().to(Float32))).to(BFloat16)
        to = thr.partition_D(cute.local_tile(mO0, tl_shape, (row, 0)))
        fro = cute.make_fragment_like(to)
        fro.store(y)
        cute.copy(catom, fro, to)
        tp = thr.partition_S(cute.local_tile(mPG, tl_shape, (1, 0)))
        frp = cute.make_fragment_like(tp)
        cute.copy(catom, tp, frp)
        y = (res1 + mGate[1] * ((mm1 * io1) * frp.load().to(Float32))).to(BFloat16)
        to = thr.partition_D(cute.local_tile(mO1, tl_shape, (row, 0)))
        fro = cute.make_fragment_like(to)
        fro.store(y)
        cute.copy(catom, fro, to)
        tp = thr.partition_S(cute.local_tile(mPG, tl_shape, (2, 0)))
        frp = cute.make_fragment_like(tp)
        cute.copy(catom, tp, frp)
        y = (res2 + mGate[2] * ((mm2 * io2) * frp.load().to(Float32))).to(BFloat16)
        to = thr.partition_D(cute.local_tile(mO2, tl_shape, (row, 0)))
        fro = cute.make_fragment_like(to)
        fro.store(y)
        cute.copy(catom, fro, to)
        tp = thr.partition_S(cute.local_tile(mPG, tl_shape, (3, 0)))
        frp = cute.make_fragment_like(tp)
        cute.copy(catom, tp, frp)
        y = (res3 + mGate[3] * ((mm3 * io3) * frp.load().to(Float32))).to(BFloat16)
        to = thr.partition_D(cute.local_tile(mO3, tl_shape, (row, 0)))
        fro = cute.make_fragment_like(to)
        fro.store(y)
        cute.copy(catom, fro, to)

    @cute.jit
    def launch(curp: cute.Pointer, invp: cute.Pointer, grp: cute.Pointer,
               w1p: cute.Pointer, w2p: cute.Pointer, stp: cute.Pointer,
               s0p: cute.Pointer, s1p: cute.Pointer, s2p: cute.Pointer,
               s3p: cute.Pointer, s4p: cute.Pointer,
               t0p: cute.Pointer, t1p: cute.Pointer, t2p: cute.Pointer, t3p: cute.Pointer,
               sgp: cute.Pointer, pgp: cute.Pointer, gatep: cute.Pointer,
               rowsp: cute.Pointer, o0p: cute.Pointer, o1p: cute.Pointer,
               o2p: cute.Pointer, o3p: cute.Pointer,
               M: Int32, stream):
        cs, ss0, ss1, ss2, ss3, ss4, ts0, ts1, ts2, ts3 = strides
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, D)
        mCur = cute.make_tensor(curp, cute.make_layout((M, D), stride=(cs, 1)))
        mInv = cute.make_tensor(invp, cute.make_layout((M,), stride=(1,)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, D), stride=(D, 1)))
        mW1 = cute.make_tensor(w1p, cute.make_layout((W, D), stride=(D, 1)))
        mW2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        mSt = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        mS0 = cute.make_tensor(s0p, cute.make_layout((M, D), stride=(ss0, 1)))
        mS1 = cute.make_tensor(s1p, cute.make_layout((M, D), stride=(ss1, 1)))
        mS2 = cute.make_tensor(s2p, cute.make_layout((M, D), stride=(ss2, 1)))
        mS3 = cute.make_tensor(s3p, cute.make_layout((M, D), stride=(ss3, 1)))
        mS4 = cute.make_tensor(s4p, cute.make_layout((M, D), stride=(ss4, 1)))
        mT0 = cute.make_tensor(t0p, cute.make_layout((M, D), stride=(ts0, 1)))
        mT1 = cute.make_tensor(t1p, cute.make_layout((M, D), stride=(ts1, 1)))
        mT2 = cute.make_tensor(t2p, cute.make_layout((M, D), stride=(ts2, 1)))
        mT3 = cute.make_tensor(t3p, cute.make_layout((M, D), stride=(ts3, 1)))
        mSG = cute.make_tensor(sgp, cute.make_layout((1, D), stride=(D, 1)))
        mPG = cute.make_tensor(pgp, cute.make_layout((R, D), stride=(D, 1)))
        mGate = cute.make_tensor(gatep, cute.make_layout((R,), stride=(1,)))
        mRows = cute.make_tensor(rowsp, cute.make_layout((M,), stride=(2,)))
        mO0 = cute.make_tensor(o0p, cute.make_layout((M, D), stride=(D, 1)))
        mO1 = cute.make_tensor(o1p, cute.make_layout((M, D), stride=(D, 1)))
        mO2 = cute.make_tensor(o2p, cute.make_layout((M, D), stride=(D, 1)))
        mO3 = cute.make_tensor(o3p, cute.make_layout((M, D), stride=(D, 1)))
        kernel(mCur, mInv, mGr, mW1, mW2, mSt, mS0, mS1, mS2, mS3, mS4,
               mT0, mT1, mT2, mT3, mSG, mPG, mGate, mRows,
               mO0, mO1, mO2, mO3, M, view, tl_shape).launch(
                   grid=[M, 1, 1], block=[threads, 1, 1], smem=smem_bytes,
                   stream=stream)

    return launch


def _compile_args():
    from cuda.bindings.driver import CUstream
    pb = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    pf = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
    pi = make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=16)
    return (pb, pb, pb, pb, pf, pf, pb, pb, pb, pb, pb,
            pb, pb, pb, pb, pb, pb, pf, pi, pb, pb, pb, pb,
            Int32(1), CUstream(0))


def _get_kernel(S, threads, indexed, shared, strides, role_split, offload_source_rms,
                fast_softmax=False, reuse_softmax_reciprocal=False, stage_residual=False,
                prefetch_residual=False, transpose_w1=False, compact_router=False):
    key = ('cross', S, threads, indexed, shared, strides, role_split,
           offload_source_rms, fast_softmax, reuse_softmax_reciprocal, stage_residual,
           prefetch_residual, transpose_w1, compact_router)
    if key not in _COMPILED:
        if role_split:
            launch = _make_cross_role(S, threads=threads, indexed=indexed,
                                      shared=shared, strides=strides,
                                      offload_source_rms=offload_source_rms,
                                      fast_softmax=fast_softmax,
                                      reuse_softmax_reciprocal=reuse_softmax_reciprocal,
                                      stage_residual=stage_residual,
                                      prefetch_residual=prefetch_residual,
                                      transpose_w1=transpose_w1,
                                      compact_router=compact_router)
        else:
            # Gathered (indexed) source rows are latency-bound, so they are kept
            # in shared memory (two CTAs/SM); aligned rows stay in registers.
            launch = _make_cross(S, threads=threads, indexed=indexed,
                                 shared=shared, strides=strides, staged=indexed)
        _COMPILED[key] = cute.compile(launch, *_compile_args())
    return _COMPILED[key]


class _Plan:
    """One prepared invocation: weights/gains packed, output buffer reserved."""

    def __init__(self, op, kw, mode):
        if op != 'cross_mudd':
            raise KeyError(op)
        w = kw['weights']
        self.current = kw['current']
        self.sources = tuple(kw['sources'])
        self.streams = tuple(kw['streams'])
        rows, width = self.current.shape
        if width != D or len(self.sources) not in (3, 5):
            raise ValueError('Unsupported Cross-MUDD geometry')
        self.M = int(rows)
        self.S = len(self.sources)
        self.indexed = kw['source_rows'] is not None
        self.rows_index = kw['source_rows']
        dev = self.current.device
        self.inv = kw['reciprocal'].reshape(-1)
        # 这里预处理各层固定权重。reciprocal 则是调用方随 current 提供的逐行逆 RMS，回放时按原地址读取。
        self.gr = w['router_gain'].contiguous().view(1, D)
        self.sg = w['source_gain'].contiguous().view(1, D)
        self.pg = w['post_gain'].contiguous().view(4, D)
        self.w1 = w['router_w1'].contiguous()
        self.w2 = w['float_w2'].view(-1)
        self.st = w['float_logits'].view(-1)
        self.gate = w['gate_gain'].view(-1)
        self.out = torch.empty((4, self.M, width), dtype=self.current.dtype, device=dev)
        # unbind 给出一块分配中的四段 [M,D]；共享残差只影响读取，四份结果的写回地址始终互不重叠。
        self.outs = tuple(self.out.unbind())
        self.shared = all(s.data_ptr() == self.current.data_ptr()
                          and s.stride() == self.current.stride() for s in self.streams)
        # 核的参数表预留五个来源地址。三来源时填满未用槽位，实际参与归一化和 softmax 的仍只有 S 项。
        src5 = list(self.sources) + [self.sources[0]] * (5 - self.S)
        self.strides = (self.current.stride(0),) + tuple(t.stride(0) for t in src5) \
            + tuple(t.stride(0) for t in self.streams)
        # Four role CTAs per row shorten the per-CTA chain; keep it only while the
        # whole grid still fits one resident wave of Hopper SMs.
        # 小行数让同一行的 Q/K/V/R 分给四个 CTA；大行数由一个 CTA 完成同一行的四路输出。
        self.role_split = 4 * self.M <= 132
        aligned_s3 = self.S == 3 and not self.indexed
        small_s3 = aligned_s3 and self.M == 8
        m32_shared_aligned = self.M == 32 and not self.indexed and self.shared
        offload_source_rms = (aligned_s3 and self.M in (8, 32)) or (
            m32_shared_aligned and self.S == 5)
        stage_residual = self.M == 32 and self.S == 5 and not self.indexed and not self.shared
        offload_source_rms = offload_source_rms or stage_residual
        fast_softmax = m32_shared_aligned
        # 行对齐 M32/S3 独立残差：复用 softmax 分母的倒数，并选用减少共享内存 bank 冲突的路由布局。
        m32_independent_s3 = self.M == 32 and aligned_s3 and not self.shared
        reuse_softmax_reciprocal = (
            self.S == 5 and (m32_shared_aligned or stage_residual)) or m32_independent_s3
        transpose_w1 = (m32_shared_aligned and self.S == 5) or stage_residual
        self.kernel = _get_kernel(self.S, 512, self.indexed, self.shared,
                                  self.strides, self.role_split, offload_source_rms,
                                  fast_softmax=fast_softmax,
                                  reuse_softmax_reciprocal=reuse_softmax_reciprocal,
                                  stage_residual=stage_residual,
                                  prefetch_residual=small_s3 and not self.shared,
                                  transpose_w1=transpose_w1,
                                  compact_router=m32_independent_s3)
        self._ptr = {}

    def _p(self, t, dt):
        key = (id(t), dt)
        p = self._ptr.get(key)
        if p is None:
            p = make_ptr(dt, t.data_ptr())
            self._ptr[key] = p
        return p

    def __call__(self):
        from cuda.bindings.driver import CUstream
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        if self.M == 0:
            return self.outs
        bf, f32, i32 = BFloat16, Float32, Int32
        srcs = list(self.sources) + [self.sources[0]] * (5 - self.S)
        strs = self.streams
        self.kernel(
            self._p(self.current, bf), self._p(self.inv, bf), self._p(self.gr, bf),
            self._p(self.w1, bf), self._p(self.w2, f32), self._p(self.st, f32),
            self._p(srcs[0], bf), self._p(srcs[1], bf), self._p(srcs[2], bf),
            self._p(srcs[3], bf), self._p(srcs[4], bf),
            self._p(strs[0], bf), self._p(strs[1], bf), self._p(strs[2], bf),
            self._p(strs[3], bf),
            self._p(self.sg, bf), self._p(self.pg, bf), self._p(self.gate, f32),
            self._p(self.rows_index if self.indexed else self.current, i32),
            self._p(self.outs[0], bf), self._p(self.outs[1], bf),
            self._p(self.outs[2], bf), self._p(self.outs[3], bf),
            Int32(self.M), stream)
        return self.outs


@triton.jit
def _project_and_source_rms(
    current, reciprocal, router_gain, w1, banks, partials, inverse,
    M: tl.constexpr, U: tl.constexpr, CS: tl.constexpr, BS: tl.constexpr,
    FS: tl.constexpr, GROUPS: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
    CF: tl.constexpr, RI: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles: tl.constexpr = triton.cdiv(M, BM)
    if pid < tiles * GROUPS:
        tile = pid // GROUPS
        group = pid % GROUPS
        rows = tile * BM + tl.arange(0, BM)
        col = tl.arange(0, 32)
        rk = group * (4096 // GROUPS) + tl.arange(0, BK)
        inv = tl.load(reciprocal + rows * RI, rows < M, 0).to(tl.float32)
        total = tl.full((BM, 32), 0, tl.float32)
        for block in range(4096 // GROUPS // BK):
            k = rk + block * BK
            x = tl.load(current + rows[:, None] * CS + k[None, :] * CF, rows[:, None] < M, 0)
            gain = tl.load(router_gain + k).to(tl.float32)
            a = (x.to(tl.float32) * inv[:, None] * gain[None, :]).to(tl.bfloat16)
            b = tl.load(w1 + col[None, :] * 4096 + k[:, None], col[None, :] < 20, 0)
            total = tl.dot(a, b, total)
        destination = (rows[:, None] * GROUPS + group) * 32 + col[None, :]
        tl.store(partials + destination, total, rows[:, None] < M)
    else:
        task = pid - tiles * GROUPS
        bank = task // U
        row = task % U
        offset = tl.arange(0, 4096)
        ptr = banks[0]
        step_r = BS[0]
        step_c = FS[0]
        for s in tl.static_range(1, 5):
            ptr = tl.where(bank == s, banks[s], ptr)
            step_r = tl.where(bank == s, BS[s], step_r)
            step_c = tl.where(bank == s, FS[s], step_c)
        x = tl.load(ptr + row * step_r + offset * step_c).to(tl.float32)
        tl.store(inverse + row * 5 + bank, tl.rsqrt(tl.sum(x * x, 0) / 4096. + 1.e-6))


@gluon.jit
def _score_and_mix_indexed(indices, banks, streams, sg, pg, gates, out,
               M: gl.constexpr, SRS: gl.constexpr, SFS: gl.constexpr,
               TRS: gl.constexpr, TFS: gl.constexpr,
               partials, w2, bias, inverse, GROUPS: gl.constexpr):
    row = gl.program_id(0)
    layout: gl.constexpr = BlockedLayout([1, 8], [1, 32], [1, 8], [1, 0])
    source_row = gl.load(indices + row)
    d = gl.arange(0, 4096, layout=gl.constexpr(SliceLayout(0, layout)))
    role = gl.arange(0, 4, layout=gl.constexpr(SliceLayout(1, layout)))
    # Use disjoint layouts for scoring and the wide vector mix.
    small: gl.constexpr = BlockedLayout([1, 1], [1, 32], [8, 1], [1, 0])
    rk = gl.arange(0, GROUPS, layout=gl.constexpr(SliceLayout(1, small)))
    hc = gl.arange(0, 32, layout=gl.constexpr(SliceLayout(0, small)))
    p = gl.load(partials + (row * GROUPS + rk[:, None]) * 32 + hc[None, :])
    h = gl.sum(p, 0).to(gl.bfloat16).to(gl.float32)
    h = (0.5 * h * (1. + gl_libdevice.erf(h * 0.7071067811865476))).to(gl.bfloat16).to(gl.float32)
    s_layout: gl.constexpr = BlockedLayout([1, 1], [1, 32], [8, 1], [1, 0])
    chan = gl.arange(0, 32, layout=gl.constexpr(SliceLayout(1, s_layout)))
    score_idx = gl.arange(0, 32, layout=gl.constexpr(SliceLayout(0, s_layout)))
    h = gl.convert_layout(h, gl.constexpr(SliceLayout(1, s_layout)))
    mat = gl.load(w2 + chan[:, None] * 32 + score_idx[None, :], chan[:, None] < 20, 0)
    scores = gl.sum(h[:, None] * mat, 0)
    scores = scores.to(gl.bfloat16).to(gl.float32) + gl.load(bias + score_idx)
    scores = gl.reshape(gl.where(score_idx % 8 < 5, scores, -float('inf')), (4, 8))
    pl: gl.constexpr = BlockedLayout([1, 1], [4, 8], [1, 8], [1, 0])
    scores = gl.convert_layout(scores, pl)
    z = gl.exp(scores - gl.max(scores, 1)[:, None])
    prob = z * (1. / gl.sum(z, 1))[:, None]
    slot = gl.arange(0, 8, layout=gl.constexpr(SliceLayout(0, pl)))
    norm = gl.load(inverse + source_row * 5 + slot, slot < 5, 0)
    weighted = prob * norm[None, :]

    value = gl.full((4, 4096), 0, gl.float32, layout)
    for s in gl.static_range(5):
        x = gl.load(banks[s] + source_row * SRS[s] + d * SFS[s]).to(gl.float32)
        w = gl.sum(gl.where(slot[None, :] == s, weighted, 0.), 1)
        p = gl.convert_layout(w, gl.constexpr(SliceLayout(1, layout)))
        value = gl.fma(p[:, None], x[None, :], value)
    value *= gl.load(sg + d).to(gl.float32)[None, :]
    inv = gl.rsqrt(gl.sum(value * value, 1) * (1. / 4096.) + 1.e-6)
    base = gl.full((4,), 0, gl.int32, gl.constexpr(SliceLayout(1, layout))) + streams[0]
    rs = gl.full((4,), TRS[0], gl.int64, gl.constexpr(SliceLayout(1, layout)))
    fs = gl.full((4,), TFS[0], gl.int64, gl.constexpr(SliceLayout(1, layout)))
    for i in gl.static_range(1, 4):
        base = gl.where(role == i, streams[i], base)
        rs = gl.where(role == i, TRS[i], rs)
        fs = gl.where(role == i, TFS[i], fs)
    residual = gl.load(base[:, None] + row * rs[:, None] + d[None, :] * fs[:, None]).to(gl.float32)
    post = gl.load(pg + role[:, None] * 4096 + d[None, :]).to(gl.float32)
    gated_inverse = gl.load(gates + role) * inv
    y = gl.fma(value * post, gated_inverse[:, None], residual)
    gl.store(out + (role[:, None] * M + row) * 4096 + d[None, :], y, cache_modifier='.wt')


@functools.lru_cache(None)
def _coeff_kernel(groups):
    warps = 1

    @cute.kernel
    def kernel(parts: cute.Tensor, packed: cute.Tensor, bias: cute.Tensor,
               inverse: cute.Tensor, indices: cute.Tensor, coeff: cute.Tensor, m: Int32):
        block, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        row = block * warps + warp
        if row < m:
            anchor = indices[row]
            slot = lane % 8
            br = Float32(0)
            if slot < 5:
                br = inverse[anchor, slot]
            acc = Float32(0)
            for g in cutlass.range_constexpr(groups):
                acc = acc + parts[row, g, lane]
            h = acc.to(BFloat16).to(Float32)
            h = (h * 0.5 * (1.0 + cute.math.erf(h * 0.7071067811865476))).to(BFloat16).to(Float32)
            value = Float32(0)
            for j in cutlass.range_constexpr(20):
                value = value + cute.arch.shuffle_sync(h, j) * packed[j, lane]
            score = value.to(BFloat16).to(Float32) + bias[lane]
            if slot >= 5:
                score = Float32(float('-inf'))
            maximum = cute.arch.warp_reduction(score, cutlass.max, threads_in_group=8)
            numer = cute.math.exp(score - maximum, fastmath=True)
            denom = cute.arch.warp_reduction(numer, operator.add, threads_in_group=8)
            coeff[row, lane] = numer / denom * br

    @cute.jit
    def launch(parts: cute.Pointer, weights: cute.Pointer, bias: cute.Pointer,
               inverse: cute.Pointer, indices: cute.Pointer, coeff: cute.Pointer,
               m: Int32, u: Int32, stream):
        p = cute.make_tensor(parts, cute.make_layout((m, groups, 32), stride=(groups * 32, 32, 1)))
        w = cute.make_tensor(weights, cute.make_layout((20, 32), stride=(32, 1)))
        a = cute.make_tensor(inverse, cute.make_layout((u, 5), stride=(5, 1)))
        b = cute.make_tensor(bias, cute.make_layout(32))
        i = cute.make_tensor(indices, cute.make_layout(m))
        c = cute.make_tensor(coeff, cute.make_layout((m, 32), stride=(32, 1)))
        kernel(p, w, b, a, i, c, m).launch(grid=[(m + warps - 1) // warps, 1, 1],
                                         block=[warps * 32, 1, 1], stream=stream)

    from cuda.bindings.driver import CUstream
    pf = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
    pi = make_ptr(Int64, 16, cute.AddressSpace.gmem, assumed_align=8)
    return cute.compile(launch, pf, pf, pf, pf, pi, pf, Int32(1), Int32(1), CUstream(0))


@triton.jit
def _mix_indexed(
    indices, coeff, banks, streams, source_gain, post_gain, gates, output,
    M: tl.constexpr, SOURCE_ROW: tl.constexpr, SOURCE_FEATURE: tl.constexpr,
    STREAM_ROW: tl.constexpr, STREAM_FEATURE: tl.constexpr,
):
    row = tl.program_id(0)
    role = tl.arange(0, 4)
    source_row = tl.load(indices + row)
    f = tl.arange(0, 4096)
    value = tl.full((4, 4096), 0, tl.float32)
    for s in tl.static_range(5):
        x = tl.load(banks[s] + source_row * SOURCE_ROW[s] + f * SOURCE_FEATURE[s]).to(tl.float32)
        p = tl.load(coeff + row * 32 + role * 8 + s)
        value = tl.fma(p[:, None], x[None, :], value)
    value *= tl.load(source_gain + f).to(tl.float32)[None, :]
    inv = tl.rsqrt(tl.sum(value * value, 1) / 4096. + 1.e-6)

    bank = tl.full((4,), 0, tl.int32) + streams[0]
    rs = tl.full((4,), STREAM_ROW[0], tl.int64)
    fs = tl.full((4,), STREAM_FEATURE[0], tl.int64)
    for i in tl.static_range(1, 4):
        bank = tl.where(role == i, streams[i], bank)
        rs = tl.where(role == i, STREAM_ROW[i], rs)
        fs = tl.where(role == i, STREAM_FEATURE[i], fs)
    residual = tl.load(bank[:, None] + row * rs[:, None] + f[None, :] * fs[:, None]).to(tl.float32)
    post = tl.load(post_gain + role[:, None] * 4096 + f[None, :]).to(tl.float32)
    gate = tl.load(gates + role)
    y = tl.fma(value * inv[:, None] * post, gate[:, None], residual)
    tl.store(output + (role[:, None] * M + row) * 4096 + f[None, :], y, cache_modifier='.cs')


class _IndexedPlan:
    """Reuse source RMS over the bank rows, then mix four roles per row CTA."""

    def __init__(self, kw):
        self.current = kw['current']
        self.indices = kw['source_rows']
        self.banks = tuple(kw['sources'])
        self.streams = tuple(kw['streams'])
        self.reciprocal = kw['reciprocal']
        weights = kw['weights']
        self.gr, self.sg, self.pg = (weights[key].contiguous() for key in
                                     ('router_gain', 'source_gain', 'post_gain'))
        self.w1 = weights['router_w1'].contiguous()

        self.w2 = weights['indexed_w2']
        self.bias = weights['indexed_logits']
        self.gates = weights['gate_gain']

        self.m = len(self.current)
        self.u = len(self.banks[0])
        self.groups, self.tile = (32, 64) if self.m <= 512 else (16, 32)
        self.source_row, self.source_feature = zip(*(t.stride() for t in self.banks))
        self.stream_row, self.stream_feature = zip(*(t.stride() for t in self.streams))
        self.out = self.current.new_empty((4, self.m, D))
        self.outputs = tuple(self.out.unbind())
        if self.m > 512:
            self.score = _coeff_kernel(self.groups)
            self.score_weights = tuple(make_ptr(Float32, t.data_ptr()) for t in (self.w2, self.bias))
            self.score_indices = make_ptr(Int64, self.indices.data_ptr())

    def __call__(self):
        # Capture these allocations in the complete call and include them in eager peak memory.
        # 索引输入有 M 个输出行、U 个物理来源行。parts 缓存每个输出行的 W1 部分和；inverse 只存 U×5 个归一化系数。
        parts = self.current.new_empty((self.m, self.groups, 32), dtype=torch.float32)
        inverse = self.current.new_empty((self.u, 5), dtype=torch.float32)
        # 同次发射给两类工作分配不同的块：按输出行做 W1 投影，按 U 个物理行计算来源逆 RMS，重复索引的行共用后者。
        grid = (triton.cdiv(self.m, self.tile) * self.groups + 5 * self.u,)
        _project_and_source_rms[grid](
            self.current, self.reciprocal, self.gr, self.w1, self.banks, parts, inverse,
            self.m, self.u, self.current.stride(0), self.source_row, self.source_feature,
            self.groups, self.tile, 64, self.current.stride(1), self.reciprocal.stride(0),
            num_warps=4, enable_fp_fusion=self.m <= 512,
        )
        if self.m <= 512:
            # 小索引路径的第二次发射同时完成打分与混合；此时才用 source_rows 找到各输出行所需的来源。
            _score_and_mix_indexed[(self.m,)](
                self.indices, self.banks, self.streams, self.sg, self.pg, self.gates, self.out,
                self.m, self.source_row, self.source_feature, self.stream_row, self.stream_feature,
                parts, self.w2, self.bias, inverse, self.groups, num_warps=8,
            )
            return self.outputs

        from cuda.bindings.driver import CUstream
        # 较大的索引路径把第二步拆开，先生成按行的系数，再由混合核读取来源并完成门控、残差和写回。
        coeff = self.current.new_empty((self.m, 32), dtype=torch.float32)
        self.score(
            make_ptr(Float32, parts.data_ptr()), *self.score_weights,
            make_ptr(Float32, inverse.data_ptr()), self.score_indices,
            make_ptr(Float32, coeff.data_ptr()), Int32(self.m), Int32(self.u),
            CUstream(torch.cuda.current_stream().cuda_stream),
        )
        _mix_indexed[(self.m,)](
            self.indices, coeff, self.banks, self.streams, self.sg, self.pg, self.gates, self.out,
            self.m, self.source_row, self.source_feature, self.stream_row, self.stream_feature,
            num_warps=8,
        )
        return self.outputs


def _needs_indexed_plan(kw):
    indices = kw['source_rows']
    sources = kw['sources']
    m = len(kw['current'])
    return (indices is not None and len(sources) == 5 and 512 <= m <= 1024
            and 0 < len(sources[0]) <= m // 2)


def prepare(op, kw, *, mode, phase, clock):
    if op != 'cross_mudd':
        raise KeyError(op)
    # 五来源索引 prefill，512≤M≤1024 且有效来源表行数≤M/2：先算物理来源行的归一化，再按索引复用。
    if _needs_indexed_plan(kw):
        return _IndexedPlan(kw)
    # 其他形状走融合路径。四路残差与 current 地址及布局相同才走共享分支。
    return _Plan(op, kw, mode)


def cross_mudd(current, sources, streams, reciprocal, weights, decoder, source_rows=None):
    # 直接入口一次准备、一次计算。重复测同一层时可复用 prepare 返回的 plan；保留旧输出时要在下一次执行前复制。
    kw = dict(current=current, sources=sources, streams=streams, reciprocal=reciprocal,
              weights=weights, decoder=decoder, source_rows=source_rows)
    return prepare('cross_mudd', kw, mode='eager', phase=None, clock=None)()
