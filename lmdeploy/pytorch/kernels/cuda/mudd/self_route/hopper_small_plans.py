# Copyright (c) OpenMMLab. All rights reserved.
"""Small-row Hopper BF16 Self-MUDD CuTe plans (``M * R <= 132``)."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import BFloat16, Float32, Int32, Uint32
from cutlass.cute.runtime import make_ptr

from .hopper_dsl import (
    ADD,
    DEFAULT_EPS,
    HIDDEN_DIM,
    PRED_GROUPS,
    expand_bf16_words,
    max_fp32,
)

_PAIRED_THREADS = 256
_PAIRED_PREFETCH_LOOKAHEAD = 0
_PAIRED_EARLY_STAGES = 4
_PAIRED_W1_ROW0 = False
_paired_output_COMPILED = {}


def _paired_output_make_role_pred(S, R, threads=512, vec_override=0, la=0, w1row0=False, early=0,
                    roles_per_cta=1):
    """Role-split kernel with experimental knobs.

    la     router register lookahead depth (0 = parent code, no prefetch);
    early  prefetch this many W1 rows before the source phase and run the router
           right after the current-row inverse; history sums move behind the dots;
    w1row0 timing-only probe: every router channel reads W1 row 0 (wrong outputs);
    the sW2 initialisation is always looped so W*W > threads works (S=5 @ 256).
    """
    if roles_per_cta != 1 and (S, R, threads, roles_per_cta) != (3, 4, 256, 2):
        raise ValueError('The two-role kernel requires S3/R4 and 256 threads')
    vec = vec_override if vec_override else (8 if threads <= 512 else 4)
    nvec = HIDDEN_DIM // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + roles_per_cta
    slots = nr + W
    rounds = (W + warps - 1) // warps
    srounds = (S + warps - 1) // warps
    inv_slots = ((S + 1 + 1 + 3) // 4) * 4
    score_slots = S * roles_per_cta
    smem_bytes = (warps * PRED_GROUPS * slots + 3 * W + W * W + inv_slots) * 4 + 256

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_tensor: cute.Tensor, view: cute.Layout, tl_shape: cute.Shape, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        # Dual-output CTA for three-source ordinary layers: halves M8/S3/R4 grid from 4 to 2 CTAs/row.
        # Both roles share source fragments, inverse RMS and W1 hidden activations; W2 scores and stores stay per-role.
        groups = R // roles_per_cta
        row = blk // groups
        role = (blk - row * groups) * roles_per_cta
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * PRED_GROUPS)),
                                    byte_alignment=4)
        sInv = smem.allocate_tensor(Float32, cute.make_layout((inv_slots,)), byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((score_slots,)), byte_alignment=4)
        shared_probs = smem.allocate_tensor(Float32, cute.make_layout((score_slots,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)

        # ---- row-independent statics first: one 16 B LDG per thread each, consumed late
        tSgr = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
        frgr = cute.make_fragment_like(tSgr)
        cute.copy(catom, tSgr, frgr)
        tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom, tSg, frg)
        gp0 = cute.make_fragment_like(tSg)
        cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (role, 0))), gp0)

        # ---- early router prefetch: the first W1 rows live in registers across the
        #      current-row sum and the barrier, so their L2 latency overlaps the
        #      source phase instead of serialising after it.
        if cutlass.const_expr(early > 0):
            epf = min(early, W)
            fws = [cute.make_fragment_like(
                thr.partition_S(cute.local_tile(router_w1, tl_shape, (0, 0)))) for _ in range(epf)]
            for j in cutlass.range_constexpr(epf):
                cute.copy(catom, thr.partition_S(
                    cute.local_tile(router_w1, tl_shape, (0 if w1row0 else j, 0))), fws[j])

        # ---- source sums of squares (per-warp partials)
        if cutlass.const_expr(early == 0):
            tX_fr0 = thr.partition_S(cute.local_tile(history_0, tl_shape, (row, 0)))
            fr0 = cute.make_fragment_like(tX_fr0)
            cute.copy(catom, tX_fr0, fr0)
            x0 = fr0.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[0, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 2):
                tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
                fr1 = cute.make_fragment_like(tX_fr1)
                cute.copy(catom, tX_fr1, fr1)
                x1 = fr1.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[1, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 3):
                tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
                fr2 = cute.make_fragment_like(tX_fr2)
                cute.copy(catom, tX_fr2, fr2)
                x2 = fr2.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[2, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 4):
                tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
                fr3 = cute.make_fragment_like(tX_fr3)
                cute.copy(catom, tX_fr3, fr3)
                x3 = fr3.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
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

        # ---- inverses: current redundant, history source i on warp i
        v = Float32(0.0)
        for _q0 in range(warps * PRED_GROUPS // 32):
            v = v + sRed[S - 1, lane + _q0 * 32]
        invc = cute.math.rsqrt(
            cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM
            + DEFAULT_EPS,
            fastmath=True,
        )
        if cutlass.const_expr(S > 1 and early == 0):
            if warp < S - 1:
                vh = Float32(0.0)
                for _q1 in range(warps * PRED_GROUPS // 32):
                    vh = vh + sRed[warp, lane + _q1 * 32]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, ADD, threads_in_group=32) / HIDDEN_DIM
                    + DEFAULT_EPS,
                    fastmath=True,
                )

        # ---- router: BF16(x*inv*gamma) then column-parallel W1 dots (all W channels:
        #      every score needs every H channel through the dense W2)
        nf = (xc * invc * frgr.load().to(Float32)).to(BFloat16).to(Float32)
        if cutlass.const_expr(early > 0):
            # prefetched rows first (no load on the critical path), then the rest;
            # history source rows and their sums move behind the router dots because
            # only the current-row inverse gates the router.
            epf = min(early, W)
            for w in cutlass.range_constexpr(epf):
                pval = cute.arch.warp_reduction(
                    (nf * fws[w].load().to(Float32)).reduce(
                        cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[nr + w, warp * 8 + lane // 4] = pval
            for w in cutlass.range_constexpr(W - epf):
                ww = epf + w
                tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (ww, 0)))
                frw = cute.make_fragment_like(tSw)
                cute.copy(catom, tSw, frw)
                pval = cute.arch.warp_reduction(
                    (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                         init_val=Float32(0.0),
                                                         reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[nr + ww, warp * 8 + lane // 4] = pval
            tX_fr0 = thr.partition_S(cute.local_tile(history_0, tl_shape, (row, 0)))
            fr0 = cute.make_fragment_like(tX_fr0)
            cute.copy(catom, tX_fr0, fr0)
            x0 = fr0.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[0, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 2):
                tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
                fr1 = cute.make_fragment_like(tX_fr1)
                cute.copy(catom, tX_fr1, fr1)
                x1 = fr1.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[1, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 3):
                tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
                fr2 = cute.make_fragment_like(tX_fr2)
                cute.copy(catom, tX_fr2, fr2)
                x2 = fr2.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[2, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 4):
                tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
                fr3 = cute.make_fragment_like(tX_fr3)
                cute.copy(catom, tX_fr3, fr3)
                x3 = fr3.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[3, warp * 8 + lane // 4] = pval
        elif cutlass.const_expr(la == 0):
            for w in cutlass.range_constexpr(W):
                rw = 0 if w1row0 else w
                tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (rw, 0)))
                frw = cute.make_fragment_like(tSw)
                cute.copy(catom, tSw, frw)
                pval = cute.arch.warp_reduction(
                    (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                         init_val=Float32(0.0),
                                                         reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[nr + w, warp * 8 + lane // 4] = pval
        else:
            nb = la + 1
            frs = [cute.make_fragment_like(
                thr.partition_S(cute.local_tile(router_w1, tl_shape, (0, 0)))) for _ in range(nb)]
            for j in cutlass.range_constexpr(min(la, W)):
                cute.copy(catom, thr.partition_S(
                    cute.local_tile(router_w1, tl_shape, (0 if w1row0 else j, 0))), frs[j])
            for w in cutlass.range_constexpr(W):
                nxt = w + la
                if nxt < W:
                    cute.copy(catom, thr.partition_S(
                        cute.local_tile(router_w1, tl_shape, (0 if w1row0 else nxt, 0))),
                        frs[nxt % nb])
                pval = cute.arch.warp_reduction(
                    (nf * frs[w % nb].load().to(Float32)).reduce(
                        cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[nr + w, warp * 8 + lane // 4] = pval
        # W*W may exceed the thread count (S=5 @ 256 threads: 400 > 256).
        for _q in cutlass.range_constexpr((W * W + threads - 1) // threads):
            idx = _q * threads + tidx
            if idx < W * W:
                sW2[idx] = router_w2[idx].to(Float32)
        cute.arch.barrier()

        if cutlass.const_expr(early > 0):
            # history inverses read partials written in the router phase; they are
            # only needed by the mix, so they run after the router barrier.
            if cutlass.const_expr(S > 1):
                if warp < S - 1:
                    vh = Float32(0.0)
                    for _q4 in range(warps * PRED_GROUPS // 32):
                        vh = vh + sRed[warp, lane + _q4 * 32]
                    sInv[warp] = cute.math.rsqrt(
                        cute.arch.warp_reduction(vh, ADD, threads_in_group=32)
                        / HIDDEN_DIM
                        + DEFAULT_EPS,
                        fastmath=True,
                    )

        # ---- channel w finished by warp w: BF16 -> GELU -> BF16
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

        # Dual-output S3/R4: six W2 scores share one W1/GELU vector, with separate softmax and output RMS per role.
        # Second role reuses the shared projection and applies the adjacent role weights to write its own slice.
        if cutlass.const_expr(roles_per_cta == 2):
            # Six warps compute the two sets of W2 logits from one hidden vector.
            if warp < score_slots:
                channel = role * S + warp
                hv = Float32(0.0)
                wv = Float32(0.0)
                if lane < W:
                    hv = sH[lane]
                    wv = sW2[channel * W + lane]
                shared_scores[warp] = cute.arch.warp_reduction(
                    hv * wv, ADD, threads_in_group=32
                ).to(BFloat16).to(Float32) + static_weight[channel].to(Float32)
            cute.arch.barrier()

            if warp < roles_per_cta:
                i = warp * S
                score0 = shared_scores[i]
                score1 = shared_scores[i + 1]
                score2 = shared_scores[i + 2]
                maximum = max_fp32(max_fp32(score0, score1), score2)
                prob0 = cute.math.exp(score0 - maximum)
                prob1 = cute.math.exp(score1 - maximum)
                prob2 = cute.math.exp(score2 - maximum)
                total = (prob0 + prob1) + prob2
                shared_probs[i] = prob0 / total
                shared_probs[i + 1] = prob1 / total
                shared_probs[i + 2] = prob2 / total
            cute.arch.barrier()

            gp1 = cute.make_fragment_like(tSg)
            tGp = thr.partition_S(cute.local_tile(post_gain, tl_shape, (role + 1, 0)))
            cute.copy(catom, tGp, gp1)

            # Each thread reuses its normalized source fragments for both mixes.
            n0 = x0 * sInv[0]
            n1 = x1 * sInv[1]
            nc = xc * invc
            gs = frg.load().to(Float32)
            mixed = []
            for j in cutlass.range_constexpr(roles_per_cta):
                i = j * S
                mix = (shared_probs[i] * n0 + shared_probs[i + 1] * n1) + shared_probs[i + 2] * nc
                value = mix * gs
                mixed.append(value)
                partial = cute.arch.warp_reduction(
                    (value * value).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                           reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[S + j, warp * PRED_GROUPS + lane // 4] = partial
            cute.arch.barrier()

            for j in cutlass.range_constexpr(roles_per_cta):
                v = Float32(0.0)
                for k in range(warps * PRED_GROUPS // 32):
                    v = v + sRed[S + j, lane + k * 32]
                inv = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM
                    + DEFAULT_EPS,
                    fastmath=True,
                )
                gp = gp0 if cutlass.const_expr(j == 0) else gp1
                out_row = (role + j) * M + row
                dst = thr.partition_D(cute.local_tile(output_tensor, tl_shape, (out_row, 0)))
                out = cute.make_fragment_like(dst)
                out.store((xc + (mixed[j] * inv) * gp.load().to(Float32)).to(BFloat16))
                cute.copy(catom, out, dst)
        else:
            # Single role per CTA: compute S scores, mix sources, add residual current, and store this role row.
            # ---- W2 GEMV for this role's S score channels
            hv = Float32(0.0)
            if lane < W:
                hv = sH[lane]
            for rd in cutlass.range_constexpr(srounds):
                i = rd * warps + warp
                if i < S:
                    w2 = role * S + i
                    wv = Float32(0.0)
                    if lane < W:
                        wv = sW2[w2 * W + lane]
                    shared_scores[i] = cute.arch.warp_reduction(hv * wv, ADD, threads_in_group=32).to(
                        BFloat16).to(Float32) + static_weight[w2].to(Float32)
            cute.arch.barrier()

            # ---- softmax for this role
            if warp == 0:
                lmax = shared_scores[0]
                if cutlass.const_expr(S > 1):
                    lmax = max_fp32(lmax, shared_scores[1])
                if cutlass.const_expr(S > 2):
                    lmax = max_fp32(lmax, shared_scores[2])
                if cutlass.const_expr(S > 3):
                    lmax = max_fp32(lmax, shared_scores[3])
                if cutlass.const_expr(S > 4):
                    lmax = max_fp32(lmax, shared_scores[4])
                p0 = cute.math.exp(shared_scores[0] - lmax)
                p1 = Float32(0.0)
                p2 = Float32(0.0)
                p3 = Float32(0.0)
                p4 = Float32(0.0)
                if cutlass.const_expr(S > 1):
                    p1 = cute.math.exp(shared_scores[1] - lmax)
                if cutlass.const_expr(S > 2):
                    p2 = cute.math.exp(shared_scores[2] - lmax)
                if cutlass.const_expr(S > 3):
                    p3 = cute.math.exp(shared_scores[3] - lmax)
                if cutlass.const_expr(S > 4):
                    p4 = cute.math.exp(shared_scores[4] - lmax)
                tot = p0
                if cutlass.const_expr(S > 1):
                    tot = tot + p1
                if cutlass.const_expr(S > 2):
                    tot = tot + p2
                if cutlass.const_expr(S > 3):
                    tot = tot + p3
                if cutlass.const_expr(S > 4):
                    tot = tot + p4
                shared_probs[0] = p0 / tot
                if cutlass.const_expr(S > 1):
                    shared_probs[1] = p1 / tot
                if cutlass.const_expr(S > 2):
                    shared_probs[2] = p2 / tot
                if cutlass.const_expr(S > 3):
                    shared_probs[3] = p3 / tot
                if cutlass.const_expr(S > 4):
                    shared_probs[4] = p4 / tot
            cute.arch.barrier()

            # ---- mix for this role: one normalized source value per source
            q0 = shared_probs[0]
            # For S=2, round probabilities to BF16 before multiplying source vectors (including current).
            if cutlass.const_expr(S == 2):
                q0 = q0.to(BFloat16).to(Float32)
            n0 = x0 * sInv[0]
            m0 = q0 * n0
            if cutlass.const_expr(S > 2):
                a0 = shared_probs[1]
                n1 = x1 * sInv[1]
                m0 = m0 + a0 * n1
            if cutlass.const_expr(S > 3):
                b0 = shared_probs[2]
                n2 = x2 * sInv[2]
                m0 = m0 + b0 * n2
            if cutlass.const_expr(S > 4):
                c0 = shared_probs[3]
                n3 = x3 * sInv[3]
                m0 = m0 + c0 * n3
            d0 = shared_probs[S - 1]
            if cutlass.const_expr(S == 2):
                d0 = d0.to(BFloat16).to(Float32)
            nc = xc * invc
            m0 = m0 + d0 * nc

            gs = frg.load().to(Float32)
            mm0 = m0 * gs
            pval = cute.arch.warp_reduction(
                (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[S, warp * 8 + lane // 4] = pval
            cute.arch.barrier()
            v = Float32(0.0)
            for _q3 in range(warps * PRED_GROUPS // 32):
                v = v + sRed[S, lane + _q3 * 32]
            io0 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM
                + DEFAULT_EPS,
                fastmath=True,
            )
            if cutlass.const_expr(S == 4):
                mm0 = mm0.to(BFloat16).to(Float32)

            out_row = role * M + row
            tO0 = thr.partition_D(cute.local_tile(output_tensor, tl_shape, (out_row, 0)))
            frO0 = cute.make_fragment_like(tO0)
            frO0.store((xc + (mm0 * io0) * gp0.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO0, tO0)

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer, w2p: cute.Pointer,
               stp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               outp: cute.Pointer, M: Int32, stream):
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
        output_tensor = cute.make_tensor(
            outp, cute.make_layout((M * R, HIDDEN_DIM), stride=(HIDDEN_DIM, 1))
        )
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
            output_tensor,
            view,
            tl_shape,
            M,
        ).launch(grid=[M * (R // roles_per_cta), 1, 1], block=[threads, 1, 1], smem=smem_bytes, stream=stream)

    return launch


def _paired_output_get_role_pred(S, R, threads, vec_override=0, la=0, w1row0=False, early=0,
                   roles_per_cta=1):
    key = ('role_pred', S, R, threads, vec_override, la, w1row0, early)
    if roles_per_cta != 1:
        key += (roles_per_cta,)
    if key not in _paired_output_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _paired_output_make_role_pred(S, R, threads, vec_override, la=la, w1row0=w1row0,
                                early=early, roles_per_cta=roles_per_cta)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _paired_output_COMPILED[key] = cute.compile(launch, *([ptr_b] * 12), Int32(1), stream)
    return _paired_output_COMPILED[key]


class FourOutputPlan:
    """One prepared invocation of the (possibly modified) role-split kernel."""

    def __init__(self, current, history, weights, clock, *, roles_per_cta=1):
        self.R, self.S = (int(x) for x in weights['static_weight'].shape)
        self.W = self.S * self.R
        self.x = current.view(-1, HIDDEN_DIM)
        self.M = self.x.shape[0]
        if len(history) != self.S - 1:
            raise ValueError('history length does not match source count')
        hist = [h.view(-1, HIDDEN_DIM) for h in history]
        self.hs = hist + [self.x] * (4 - len(hist))
        dev = self.x.device
        # Pack all R role outputs into one contiguous buffer of R*M rows; callers must copy to retain across calls.
        self.buf = torch.empty((self.M * self.R, HIDDEN_DIM), dtype=self.x.dtype, device=dev)
        self.outs = [self.buf[r * self.M:(r + 1) * self.M] for r in range(self.R)]
        self.out4 = self.outs + [self.outs[0]] * (4 - self.R)
        # Gains depend only on layer weights; per-token inverse RMS and routing probabilities run per call.
        self.gs = weights['source_gain'].contiguous().view(1, HIDDEN_DIM)
        self.gp = weights['post_gain'].contiguous().view(self.R, HIDDEN_DIM)
        self.grn = weights['router_gain'].contiguous().view(1, HIDDEN_DIM)
        self.w1 = weights['router_w1'].contiguous()
        self.w2flat = weights['router_w2'].contiguous().view(-1)
        self.stflat = weights['static_weight'].contiguous().view(-1)
        self.threads = _PAIRED_THREADS
        self.vec = 4 if (self.S, self.R) == (3, 4) else 0
        self.la = _PAIRED_PREFETCH_LOOKAHEAD
        self.early = _PAIRED_EARLY_STAGES
        self.w1row0 = _PAIRED_W1_ROW0
        self.kernel = _paired_output_get_role_pred(self.S, self.R, self.threads,
                                                 self.vec, la=self.la,
                                                 w1row0=self.w1row0,
                                                 early=self.early,
                                                 roles_per_cta=roles_per_cta)
        self._ptr = {}
        self._current = current

    def _p(self, t, dt):
        key = (id(t), dt)
        if key not in self._ptr:
            self._ptr[key] = make_ptr(dt, t.data_ptr())
        return self._ptr[key]

    def __call__(self):
        from cuda.bindings.driver import CUstream
        bf = BFloat16
        stream = torch.cuda.current_stream().cuda_stream
        self.kernel(self._p(self.hs[0], bf), self._p(self.hs[1], bf),
                    self._p(self.hs[2], bf), self._p(self.hs[3], bf),
                    self._p(self.x, bf), self._p(self.grn, bf), self._p(self.w1, bf),
                    self._p(self.w2flat, bf), self._p(self.stflat, bf),
                    self._p(self.gs, bf), self._p(self.gp, bf), self._p(self.buf, bf),
                    Int32(self.M), CUstream(stream))
        return tuple(o.view_as(self._current) for o in self.out4)


_single_output_COMPILED = {}


def _single_output_make_role_pred(S, R, threads=512, vec_override=0, merge=False, probe='', early=False):
    vec = vec_override if vec_override else (8 if threads <= 512 else 4)
    nvec = HIDDEN_DIM // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + 1
    slots = nr + W
    rounds = (W + warps - 1) // warps
    srounds = (S + warps - 1) // warps
    inv_slots = ((S + 1 + 1 + 3) // 4) * 4
    smem_bytes = warps * PRED_GROUPS * slots * 4 + (3 * W + W * W) * 4 + inv_slots * 4 + 256

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_tensor: cute.Tensor, view: cute.Layout, tl_shape: cute.Shape, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        row = blk // R
        role = blk - row * R
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * PRED_GROUPS)),
                                    byte_alignment=4)
        sInv = smem.allocate_tensor(Float32, cute.make_layout((inv_slots,)), byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((S,)), byte_alignment=4)
        shared_probs = smem.allocate_tensor(Float32, cute.make_layout((S,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)

        # ---- row-independent statics first: one 16 B LDG per thread each, consumed late
        tSgr = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
        frgr = cute.make_fragment_like(tSgr)
        cute.copy(catom, tSgr, frgr)
        tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom, tSg, frg)
        gp0 = cute.make_fragment_like(tSg)
        cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (role, 0))), gp0)

        # ---- source sums of squares (per-warp partials)
        tX_fr0 = thr.partition_S(cute.local_tile(history_0, tl_shape, (row, 0)))
        fr0 = cute.make_fragment_like(tX_fr0)
        cute.copy(catom, tX_fr0, fr0)
        x0 = fr0.load().to(Float32)
        if cutlass.const_expr(not early):
            pval = cute.arch.warp_reduction(
                (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[0, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 2):
            tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
            fr1 = cute.make_fragment_like(tX_fr1)
            cute.copy(catom, tX_fr1, fr1)
            x1 = fr1.load().to(Float32)
            if cutlass.const_expr(not early):
                pval = cute.arch.warp_reduction(
                    (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[1, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 3):
            tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fr2 = cute.make_fragment_like(tX_fr2)
            cute.copy(catom, tX_fr2, fr2)
            x2 = fr2.load().to(Float32)
            if cutlass.const_expr(not early):
                pval = cute.arch.warp_reduction(
                    (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[2, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 4):
            tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fr3 = cute.make_fragment_like(tX_fr3)
            cute.copy(catom, tX_fr3, fr3)
            x3 = fr3.load().to(Float32)
            if cutlass.const_expr(not early):
                pval = cute.arch.warp_reduction(
                    (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[3, warp * 8 + lane // 4] = pval
        tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        cute.copy(catom, tX_frc, frc)
        xc = frc.load().to(Float32)
        if cutlass.const_expr(early):
            # ---- prefetch the router rows into registers while the source rows are
            #      still in flight; the dots start as soon as the current-row scalar
            #      inverse RMS is known.
            tW0 = thr.partition_S(cute.local_tile(router_w1, tl_shape, (0, 0)))
            fw0 = cute.make_fragment_like(tW0)
            cute.copy(catom, tW0, fw0)
            if cutlass.const_expr(W > 1):
                tW1 = thr.partition_S(cute.local_tile(router_w1, tl_shape, (1, 0)))
                fw1 = cute.make_fragment_like(tW1)
                cute.copy(catom, tW1, fw1)
            if cutlass.const_expr(W > 2):
                tW2 = thr.partition_S(cute.local_tile(router_w1, tl_shape, (2, 0)))
                fw2 = cute.make_fragment_like(tW2)
                cute.copy(catom, tW2, fw2)
            if cutlass.const_expr(W > 3):
                tW3 = thr.partition_S(cute.local_tile(router_w1, tl_shape, (3, 0)))
                fw3 = cute.make_fragment_like(tW3)
                cute.copy(catom, tW3, fw3)
            if cutlass.const_expr(W > 4):
                tW4 = thr.partition_S(cute.local_tile(router_w1, tl_shape, (4, 0)))
                fw4 = cute.make_fragment_like(tW4)
                cute.copy(catom, tW4, fw4)
        pval = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=4)
        sRed[S - 1, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(merge):
            # ---- merged phase: the router dot on BF16(xc*gamma) does not need the
            #      scalar inverse RMS, so run it in the same phase as the source
            #      sums; the inverse is folded in before the GELU BF16 rounding.
            s_ = (xc * frgr.load().to(Float32)).to(BFloat16).to(Float32)
            for w in cutlass.range_constexpr(W):
                tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
                frw = cute.make_fragment_like(tSw)
                cute.copy(catom, tSw, frw)
                pval = cute.arch.warp_reduction(
                    (s_ * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                         init_val=Float32(0.0),
                                                         reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[nr + w, warp * 8 + lane // 4] = pval
            if tidx < W * W:
                sW2[tidx] = router_w2[tidx].to(Float32)
        cute.arch.barrier()

        # ---- inverses: current redundant, history source i on warp i
        v = Float32(0.0)
        for _q0 in range(warps * PRED_GROUPS // 32):
            v = v + sRed[S - 1, lane + _q0 * 32]
        invc = cute.math.rsqrt(
            cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM
            + DEFAULT_EPS,
            fastmath=True,
        )
        if cutlass.const_expr(S > 1 and not early):
            if warp < S - 1:
                vh = Float32(0.0)
                for _q1 in range(warps * PRED_GROUPS // 32):
                    vh = vh + sRed[warp, lane + _q1 * 32]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, ADD, threads_in_group=32) / HIDDEN_DIM
                    + DEFAULT_EPS,
                    fastmath=True,
                )

        # ---- router: BF16(x*inv*gamma) then column-parallel W1 dots (all W channels:
        #      every score needs every H channel through the dense W2)
        if cutlass.const_expr(not merge):
            if cutlass.const_expr(early):
                # router dots on the register-prefetched W1 rows; history RMS sums
                # move into the same phase (they are only needed by the mix).
                nf = (xc * invc * frgr.load().to(Float32)).to(BFloat16).to(Float32)
                pval = cute.arch.warp_reduction(
                    (nf * fw0.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                         init_val=Float32(0.0),
                                                         reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[nr + 0, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(W > 1):
                    pval = cute.arch.warp_reduction(
                        (nf * fw1.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                             init_val=Float32(0.0),
                                                             reduction_profile=0),
                        ADD, threads_in_group=4)
                    sRed[nr + 1, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(W > 2):
                    pval = cute.arch.warp_reduction(
                        (nf * fw2.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                             init_val=Float32(0.0),
                                                             reduction_profile=0),
                        ADD, threads_in_group=4)
                    sRed[nr + 2, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(W > 3):
                    pval = cute.arch.warp_reduction(
                        (nf * fw3.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                             init_val=Float32(0.0),
                                                             reduction_profile=0),
                        ADD, threads_in_group=4)
                    sRed[nr + 3, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(W > 4):
                    pval = cute.arch.warp_reduction(
                        (nf * fw4.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                             init_val=Float32(0.0),
                                                             reduction_profile=0),
                        ADD, threads_in_group=4)
                    sRed[nr + 4, warp * 8 + lane // 4] = pval
                pval = cute.arch.warp_reduction(
                    (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[0, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(S > 2):
                    pval = cute.arch.warp_reduction(
                        (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                         reduction_profile=0),
                        ADD, threads_in_group=4)
                    sRed[1, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(S > 3):
                    pval = cute.arch.warp_reduction(
                        (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                         reduction_profile=0),
                        ADD, threads_in_group=4)
                    sRed[2, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(S > 4):
                    pval = cute.arch.warp_reduction(
                        (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                         reduction_profile=0),
                        ADD, threads_in_group=4)
                    sRed[3, warp * 8 + lane // 4] = pval
            else:
                nf = (xc * invc * frgr.load().to(Float32)).to(BFloat16).to(Float32)
                for w in cutlass.range_constexpr(W):
                    tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
                    frw = cute.make_fragment_like(tSw)
                    cute.copy(catom, tSw, frw)
                    pval = cute.arch.warp_reduction(
                        (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                             init_val=Float32(0.0),
                                                             reduction_profile=0),
                        ADD, threads_in_group=4)
                    sRed[nr + w, warp * 8 + lane // 4] = pval
            if tidx < W * W:
                sW2[tidx] = router_w2[tidx].to(Float32)
            cute.arch.barrier()
        if cutlass.const_expr(early):
            if cutlass.const_expr(S > 1):
                if warp < S - 1:
                    vh = Float32(0.0)
                    for _q4 in range(warps * PRED_GROUPS // 32):
                        vh = vh + sRed[warp, lane + _q4 * 32]
                    sInv[warp] = cute.math.rsqrt(
                        cute.arch.warp_reduction(vh, ADD, threads_in_group=32)
                        / HIDDEN_DIM
                        + DEFAULT_EPS,
                        fastmath=True,
                    )

        # ---- channel w finished by warp w: BF16 -> GELU -> BF16
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                v = Float32(0.0)
                for _q2 in range(warps * PRED_GROUPS // 32):
                    v = v + sRed[nr + w, lane + _q2 * 32]
                h1 = cute.arch.warp_reduction(v, ADD, threads_in_group=32)
                if cutlass.const_expr(merge):
                    # scalar inverse RMS folded in after the raw dot
                    h1 = h1 * invc
                h1 = h1.to(BFloat16).to(Float32)
                sH[w] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
        cute.arch.barrier()

        # ---- W2 GEMV for this role's S score channels
        hv = Float32(0.0)
        if lane < W:
            hv = sH[lane]
        for rd in cutlass.range_constexpr(srounds):
            i = rd * warps + warp
            if i < S:
                w2 = role * S + i
                wv = Float32(0.0)
                if lane < W:
                    wv = sW2[w2 * W + lane]
                shared_scores[i] = cute.arch.warp_reduction(hv * wv, ADD, threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax for this role
        if warp == 0:
            lmax = shared_scores[0]
            if cutlass.const_expr(S > 1):
                lmax = max_fp32(lmax, shared_scores[1])
            if cutlass.const_expr(S > 2):
                lmax = max_fp32(lmax, shared_scores[2])
            if cutlass.const_expr(S > 3):
                lmax = max_fp32(lmax, shared_scores[3])
            if cutlass.const_expr(S > 4):
                lmax = max_fp32(lmax, shared_scores[4])
            p0 = cute.math.exp(shared_scores[0] - lmax)
            p1 = Float32(0.0)
            p2 = Float32(0.0)
            p3 = Float32(0.0)
            p4 = Float32(0.0)
            if cutlass.const_expr(S > 1):
                p1 = cute.math.exp(shared_scores[1] - lmax)
            if cutlass.const_expr(S > 2):
                p2 = cute.math.exp(shared_scores[2] - lmax)
            if cutlass.const_expr(S > 3):
                p3 = cute.math.exp(shared_scores[3] - lmax)
            if cutlass.const_expr(S > 4):
                p4 = cute.math.exp(shared_scores[4] - lmax)
            tot = p0
            if cutlass.const_expr(S > 1):
                tot = tot + p1
            if cutlass.const_expr(S > 2):
                tot = tot + p2
            if cutlass.const_expr(S > 3):
                tot = tot + p3
            if cutlass.const_expr(S > 4):
                tot = tot + p4
            shared_probs[0] = p0 / tot
            if cutlass.const_expr(S > 1):
                shared_probs[1] = p1 / tot
            if cutlass.const_expr(S > 2):
                shared_probs[2] = p2 / tot
            if cutlass.const_expr(S > 3):
                shared_probs[3] = p3 / tot
            if cutlass.const_expr(S > 4):
                shared_probs[4] = p4 / tot
        cute.arch.barrier()

        # ---- mix for this role: one normalized source value per source
        q0 = shared_probs[0]
        if cutlass.const_expr(S == 2):
            q0 = q0.to(BFloat16).to(Float32)
        n0 = x0 * sInv[0]
        m0 = q0 * n0
        if cutlass.const_expr(S > 2):
            a0 = shared_probs[1]
            n1 = x1 * sInv[1]
            m0 = m0 + a0 * n1
        if cutlass.const_expr(S > 3):
            b0 = shared_probs[2]
            n2 = x2 * sInv[2]
            m0 = m0 + b0 * n2
        if cutlass.const_expr(S > 4):
            c0 = shared_probs[3]
            n3 = x3 * sInv[3]
            m0 = m0 + c0 * n3
        d0 = shared_probs[S - 1]
        if cutlass.const_expr(S == 2):
            d0 = d0.to(BFloat16).to(Float32)
        nc = xc * invc
        m0 = m0 + d0 * nc

        gs = frg.load().to(Float32)
        mm0 = m0 * gs
        pval = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0),
            ADD, threads_in_group=4)
        sRed[S, warp * 8 + lane // 4] = pval
        cute.arch.barrier()
        v = Float32(0.0)
        for _q3 in range(warps * PRED_GROUPS // 32):
            v = v + sRed[S, lane + _q3 * 32]
        io0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM
            + DEFAULT_EPS,
            fastmath=True,
        )
        if cutlass.const_expr(S == 4):
            mm0 = mm0.to(BFloat16).to(Float32)

        out_row = role * M + row
        tO0 = thr.partition_D(cute.local_tile(output_tensor, tl_shape, (out_row, 0)))
        frO0 = cute.make_fragment_like(tO0)
        frO0.store((xc + (mm0 * io0) * gp0.load().to(Float32)).to(BFloat16))
        cute.copy(catom, frO0, tO0)

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer, w2p: cute.Pointer,
               stp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               outp: cute.Pointer, M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, HIDDEN_DIM)
        src_stride = (0, 1) if probe == 'srcrow0' else (HIDDEN_DIM, 1)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, HIDDEN_DIM), stride=src_stride))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, HIDDEN_DIM), stride=src_stride))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, HIDDEN_DIM), stride=src_stride))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, HIDDEN_DIM), stride=src_stride))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, HIDDEN_DIM), stride=src_stride))
        mGr = cute.make_tensor(grp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        w1_stride = (0, 1) if probe == 'w1row0' else (HIDDEN_DIM, 1)
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, HIDDEN_DIM), stride=w1_stride))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_tensor = cute.make_tensor(
            outp, cute.make_layout((M * R, HIDDEN_DIM), stride=(HIDDEN_DIM, 1))
        )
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
            output_tensor,
            view,
            tl_shape,
            M,
        ).launch(grid=[M * R, 1, 1], block=[threads, 1, 1], smem=smem_bytes, stream=stream)

    return launch


def _single_output_get_role_pred(S, R, threads, vec_override=0, merge=False, probe='', early=False):
    key = ('role_pred_r1', S, R, threads, vec_override, merge, probe, early)
    if key not in _single_output_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _single_output_make_role_pred(S, R, threads, vec_override, merge, probe, early)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _single_output_COMPILED[key] = cute.compile(launch, *([ptr_b] * 12), Int32(1), stream)
    return _single_output_COMPILED[key]


def _single_output_threads(S, R):
    return 512 if (S, R) == (5, 4) else 256


def _single_output_vec(S, R):
    # Measured (two independent 8-set sweeps): the 4-element vector width is
    # faster only for (S=3, R=4); every other shape prefers the default width.
    return 4 if (S, R) == (3, 4) else 0


class SingleOutputPrefetchPlan:
    """One prepared invocation of the role-split kernel."""

    def __init__(self, current, history, weights, clock, merge=False, probe='', early=False):
        self.R, self.S = (int(x) for x in weights['static_weight'].shape)
        self.W = self.S * self.R
        self.x = current.view(-1, HIDDEN_DIM)
        self.M = self.x.shape[0]
        if len(history) != self.S - 1:
            raise ValueError('history length does not match source count')
        hist = [h.view(-1, HIDDEN_DIM) for h in history]
        self.hs = hist + [self.x] * (4 - len(hist))
        dev = self.x.device
        self.buf = torch.empty((self.M * self.R, HIDDEN_DIM), dtype=self.x.dtype, device=dev)
        self.outs = [self.buf[r * self.M:(r + 1) * self.M] for r in range(self.R)]
        self.out4 = self.outs + [self.outs[0]] * (4 - self.R)
        self.gs = weights['source_gain'].contiguous().view(1, HIDDEN_DIM)
        self.gp = weights['post_gain'].contiguous().view(self.R, HIDDEN_DIM)
        self.grn = weights['router_gain'].contiguous().view(1, HIDDEN_DIM)
        self.w1 = weights['router_w1'].contiguous()
        self.w2flat = weights['router_w2'].contiguous().view(-1)
        self.stflat = weights['static_weight'].contiguous().view(-1)
        self.kernel = _single_output_get_role_pred(self.S, self.R, _single_output_threads(self.S, self.R),
                                                 _single_output_vec(self.S, self.R), merge=merge,
                                                 probe=probe, early=early)
        self._ptr = {}
        self._current = current

    def _p(self, t, dt):
        key = (id(t), dt)
        if key not in self._ptr:
            self._ptr[key] = make_ptr(dt, t.data_ptr())
        return self._ptr[key]

    def __call__(self):
        from cuda.bindings.driver import CUstream
        bf = BFloat16
        stream = torch.cuda.current_stream().cuda_stream
        self.kernel(self._p(self.hs[0], bf), self._p(self.hs[1], bf),
                    self._p(self.hs[2], bf), self._p(self.hs[3], bf),
                    self._p(self.x, bf), self._p(self.grn, bf), self._p(self.w1, bf),
                    self._p(self.w2flat, bf), self._p(self.stflat, bf),
                    self._p(self.gs, bf), self._p(self.gp, bf), self._p(self.buf, bf),
                    Int32(self.M), CUstream(stream))
        return tuple(o.view_as(self._current) for o in self.out4)


_bf16_output_COMPILED = {}


def _bf16_output_make_role_pred(S, R, threads=512, vec_override=0, la=0, w1row0=False, early=0, conv=0):
    """Role-split kernel with experimental knobs.

    la     router register lookahead depth (0 = parent code, no prefetch);
    early  prefetch this many W1 rows before the source phase and run the router
           right after the current-row inverse; history sums move behind the dots;
    w1row0 timing-only probe: every router channel reads W1 row 0 (wrong outputs);
    the sW2 initialisation is always looped so W*W > threads works (S=5 @ 256).
    """
    vec = vec_override if vec_override else (8 if threads <= 512 else 4)
    nvec = HIDDEN_DIM // (threads * vec)
    vecu = vec // 2
    nvecu = (HIDDEN_DIM // 2) // (threads * vecu)
    nwords = vec * nvec // 2
    warps = threads // 32
    W = S * R
    nr = S + 1
    slots = nr + W
    rounds = (W + warps - 1) // warps
    srounds = (S + warps - 1) // warps
    inv_slots = ((S + 1 + 1 + 3) // 4) * 4
    smem_bytes = warps * PRED_GROUPS * slots * 4 + (3 * W + W * W) * 4 + inv_slots * 4 + 256

    @cute.kernel
    def kernel(
        history_0: cute.Tensor,
        history_1: cute.Tensor,
        history_2: cute.Tensor,
        history_3: cute.Tensor,
        current_tensor: cute.Tensor,
        mGr: cute.Tensor,
        router_w1: cute.Tensor,
        router_w1_bits: cute.Tensor,
        history_0_bits: cute.Tensor,
        history_1_bits: cute.Tensor,
        history_2_bits: cute.Tensor,
        history_3_bits: cute.Tensor,
        current_tensor_bits: cute.Tensor,
        mGru: cute.Tensor,
        source_gain_bits: cute.Tensor,
        post_gain_bits: cute.Tensor,
        router_w2: cute.Tensor,
        static_weight: cute.Tensor,
        source_gain: cute.Tensor,
        post_gain: cute.Tensor,
        output_tensor: cute.Tensor,
        view: cute.Layout,
        viewu: cute.Layout,
        tl_shape: cute.Shape,
        M: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        row = blk // R
        role = blk - row * R
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * PRED_GROUPS)),
                                    byte_alignment=4)
        sInv = smem.allocate_tensor(Float32, cute.make_layout((inv_slots,)), byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((S,)), byte_alignment=4)
        shared_probs = smem.allocate_tensor(Float32, cute.make_layout((S,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        xshape = thr.partition_S(cute.local_tile(history_0, tl_shape, (0, 0))).shape
        if cutlass.const_expr(conv):
            catom_u = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Uint32,
                                          num_bits_per_copy=16 * vec)
            tiled_u = cute.make_tiled_copy(catom_u, viewu, tl_shape)
            thr_u = tiled_u.get_slice(tidx)

        # ---- row-independent statics first: one 16 B LDG per thread each, consumed late
        if cutlass.const_expr(conv):
            tSgr = thr_u.partition_S(cute.local_tile(mGru, tl_shape, (0, 0)))
            frgr = cute.make_fragment_like(tSgr)
            cute.copy(catom_u, tSgr, frgr)
        else:
            tSgr = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
            frgr = cute.make_fragment_like(tSgr)
            cute.copy(catom, tSgr, frgr)
        if cutlass.const_expr(conv):
            tSg = thr_u.partition_S(cute.local_tile(source_gain_bits, tl_shape, (0, 0)))
            frg = cute.make_fragment_like(tSg)
            cute.copy(catom_u, tSg, frg)
            gp0 = cute.make_fragment_like(tSg)
            cute.copy(catom_u, thr_u.partition_S(cute.local_tile(post_gain_bits, tl_shape, (role, 0))), gp0)
        else:
            tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
            frg = cute.make_fragment_like(tSg)
            cute.copy(catom, tSg, frg)
            gp0 = cute.make_fragment_like(tSg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (role, 0))), gp0)

        # ---- early router prefetch: the first W1 rows live in registers across the
        #      current-row sum and the barrier, so their L2 latency overlaps the
        #      source phase instead of serialising after it.
        if cutlass.const_expr(early > 0):
            epf = min(early, W)
            if cutlass.const_expr(conv):
                fws = [cute.make_fragment_like(
                    thr_u.partition_S(cute.local_tile(router_w1_bits, tl_shape, (0, 0)))) for _ in range(epf)]
                for j in cutlass.range_constexpr(epf):
                    cute.copy(catom_u, thr_u.partition_S(
                        cute.local_tile(router_w1_bits, tl_shape, (0 if w1row0 else j, 0))), fws[j])
            else:
                fws = [cute.make_fragment_like(
                    thr.partition_S(cute.local_tile(router_w1, tl_shape, (0, 0)))) for _ in range(epf)]
                for j in cutlass.range_constexpr(epf):
                    cute.copy(catom, thr.partition_S(
                        cute.local_tile(router_w1, tl_shape, (0 if w1row0 else j, 0))), fws[j])

        # ---- source sums of squares (per-warp partials)
        if cutlass.const_expr(early == 0):
            if cutlass.const_expr(conv):
                tX_fr0 = thr_u.partition_S(cute.local_tile(history_0_bits, tl_shape, (row, 0)))
            else:
                tX_fr0 = thr.partition_S(cute.local_tile(history_0, tl_shape, (row, 0)))
            fr0 = cute.make_fragment_like(tX_fr0)
            if cutlass.const_expr(conv):
                cute.copy(catom_u, tX_fr0, fr0)
                x0 = expand_bf16_words(fr0.load(), xshape, nwords)
            else:
                cute.copy(catom, tX_fr0, fr0)
                x0 = fr0.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[0, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 2):
                if cutlass.const_expr(conv):
                    tX_fr1 = thr_u.partition_S(cute.local_tile(history_1_bits, tl_shape, (row, 0)))
                else:
                    tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
                fr1 = cute.make_fragment_like(tX_fr1)
                if cutlass.const_expr(conv):
                    cute.copy(catom_u, tX_fr1, fr1)
                    x1 = expand_bf16_words(fr1.load(), xshape, nwords)
                else:
                    cute.copy(catom, tX_fr1, fr1)
                    x1 = fr1.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[1, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 3):
                if cutlass.const_expr(conv):
                    tX_fr2 = thr_u.partition_S(cute.local_tile(history_2_bits, tl_shape, (row, 0)))
                else:
                    tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
                fr2 = cute.make_fragment_like(tX_fr2)
                if cutlass.const_expr(conv):
                    cute.copy(catom_u, tX_fr2, fr2)
                    x2 = expand_bf16_words(fr2.load(), xshape, nwords)
                else:
                    cute.copy(catom, tX_fr2, fr2)
                    x2 = fr2.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[2, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 4):
                if cutlass.const_expr(conv):
                    tX_fr3 = thr_u.partition_S(cute.local_tile(history_3_bits, tl_shape, (row, 0)))
                else:
                    tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
                fr3 = cute.make_fragment_like(tX_fr3)
                if cutlass.const_expr(conv):
                    cute.copy(catom_u, tX_fr3, fr3)
                    x3 = expand_bf16_words(fr3.load(), xshape, nwords)
                else:
                    cute.copy(catom, tX_fr3, fr3)
                    x3 = fr3.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[3, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(conv):
            tX_frc = thr_u.partition_S(cute.local_tile(current_tensor_bits, tl_shape, (row, 0)))
        else:
            tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        if cutlass.const_expr(conv):
            cute.copy(catom_u, tX_frc, frc)
            xc = expand_bf16_words(frc.load(), xshape, nwords)
        else:
            cute.copy(catom, tX_frc, frc)
            xc = frc.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=4)
        sRed[S - 1, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- inverses: current redundant, history source i on warp i
        v = Float32(0.0)
        for _q0 in range(warps * PRED_GROUPS // 32):
            v = v + sRed[S - 1, lane + _q0 * 32]
        invc = cute.math.rsqrt(
            cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM
            + DEFAULT_EPS,
            fastmath=True,
        )
        if cutlass.const_expr(S > 1 and early == 0):
            if warp < S - 1:
                vh = Float32(0.0)
                for _q1 in range(warps * PRED_GROUPS // 32):
                    vh = vh + sRed[warp, lane + _q1 * 32]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, ADD, threads_in_group=32) / HIDDEN_DIM
                    + DEFAULT_EPS,
                    fastmath=True,
                )

        # ---- router: BF16(x*inv*gamma) then column-parallel W1 dots (all W channels:
        #      every score needs every H channel through the dense W2)
        if cutlass.const_expr(conv):
            nf = (xc * invc * expand_bf16_words(frgr.load(), xshape, nwords)).to(
                BFloat16).to(Float32)
        else:
            nf = (xc * invc * frgr.load().to(Float32)).to(BFloat16).to(Float32)
        if cutlass.const_expr(early > 0):
            # prefetched rows first (no load on the critical path), then the rest;
            # history source rows and their sums move behind the router dots because
            # only the current-row inverse gates the router.
            epf = min(early, W)
            for w in cutlass.range_constexpr(epf):
                if cutlass.const_expr(conv):
                    wvx = expand_bf16_words(fws[w].load(), nf.shape, nwords)
                else:
                    wvx = fws[w].load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (nf * wvx).reduce(
                        cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[nr + w, warp * 8 + lane // 4] = pval
            for w in cutlass.range_constexpr(W - epf):
                ww = epf + w
                if cutlass.const_expr(conv):
                    tSw = thr_u.partition_S(cute.local_tile(router_w1_bits, tl_shape, (ww, 0)))
                    frw = cute.make_fragment_like(tSw)
                    cute.copy(catom_u, tSw, frw)
                    wvx = expand_bf16_words(frw.load(), nf.shape, nwords)
                else:
                    tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (ww, 0)))
                    frw = cute.make_fragment_like(tSw)
                    cute.copy(catom, tSw, frw)
                    wvx = frw.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (nf * wvx).reduce(cute.ReductionOp.ADD,
                                     init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[nr + ww, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(conv):
                tX_fr0 = thr_u.partition_S(cute.local_tile(history_0_bits, tl_shape, (row, 0)))
            else:
                tX_fr0 = thr.partition_S(cute.local_tile(history_0, tl_shape, (row, 0)))
            fr0 = cute.make_fragment_like(tX_fr0)
            if cutlass.const_expr(conv):
                cute.copy(catom_u, tX_fr0, fr0)
                x0 = expand_bf16_words(fr0.load(), xshape, nwords)
            else:
                cute.copy(catom, tX_fr0, fr0)
                x0 = fr0.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[0, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 2):
                tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
                fr1 = cute.make_fragment_like(tX_fr1)
                cute.copy(catom, tX_fr1, fr1)
                x1 = fr1.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[1, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 3):
                tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
                fr2 = cute.make_fragment_like(tX_fr2)
                cute.copy(catom, tX_fr2, fr2)
                x2 = fr2.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[2, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 4):
                tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
                fr3 = cute.make_fragment_like(tX_fr3)
                cute.copy(catom, tX_fr3, fr3)
                x3 = fr3.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[3, warp * 8 + lane // 4] = pval
        elif cutlass.const_expr(la == 0):
            for w in cutlass.range_constexpr(W):
                rw = 0 if w1row0 else w
                tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (rw, 0)))
                frw = cute.make_fragment_like(tSw)
                cute.copy(catom, tSw, frw)
                pval = cute.arch.warp_reduction(
                    (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                         init_val=Float32(0.0),
                                                         reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[nr + w, warp * 8 + lane // 4] = pval
        else:
            nb = la + 1
            frs = [cute.make_fragment_like(
                thr.partition_S(cute.local_tile(router_w1, tl_shape, (0, 0)))) for _ in range(nb)]
            for j in cutlass.range_constexpr(min(la, W)):
                cute.copy(catom, thr.partition_S(
                    cute.local_tile(router_w1, tl_shape, (0 if w1row0 else j, 0))), frs[j])
            for w in cutlass.range_constexpr(W):
                nxt = w + la
                if nxt < W:
                    cute.copy(catom, thr.partition_S(
                        cute.local_tile(router_w1, tl_shape, (0 if w1row0 else nxt, 0))),
                        frs[nxt % nb])
                pval = cute.arch.warp_reduction(
                    (nf * frs[w % nb].load().to(Float32)).reduce(
                        cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                    ADD, threads_in_group=4)
                sRed[nr + w, warp * 8 + lane // 4] = pval
        # W*W may exceed the thread count (S=5 @ 256 threads: 400 > 256).
        for _q in cutlass.range_constexpr((W * W + threads - 1) // threads):
            idx = _q * threads + tidx
            if idx < W * W:
                sW2[idx] = router_w2[idx].to(Float32)
        cute.arch.barrier()

        if cutlass.const_expr(early > 0):
            # history inverses read partials written in the router phase; they are
            # only needed by the mix, so they run after the router barrier.
            if cutlass.const_expr(S > 1):
                if warp < S - 1:
                    vh = Float32(0.0)
                    for _q4 in range(warps * PRED_GROUPS // 32):
                        vh = vh + sRed[warp, lane + _q4 * 32]
                    sInv[warp] = cute.math.rsqrt(
                        cute.arch.warp_reduction(vh, ADD, threads_in_group=32) / HIDDEN_DIM
                        + DEFAULT_EPS,
                        fastmath=True,
                    )

        # ---- channel w finished by warp w: BF16 -> GELU -> BF16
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

        # ---- W2 GEMV for this role's S score channels
        hv = Float32(0.0)
        if lane < W:
            hv = sH[lane]
        for rd in cutlass.range_constexpr(srounds):
            i = rd * warps + warp
            if i < S:
                w2 = role * S + i
                wv = Float32(0.0)
                if lane < W:
                    wv = sW2[w2 * W + lane]
                shared_scores[i] = cute.arch.warp_reduction(hv * wv, ADD, threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax for this role
        if warp == 0:
            lmax = shared_scores[0]
            if cutlass.const_expr(S > 1):
                lmax = max_fp32(lmax, shared_scores[1])
            if cutlass.const_expr(S > 2):
                lmax = max_fp32(lmax, shared_scores[2])
            if cutlass.const_expr(S > 3):
                lmax = max_fp32(lmax, shared_scores[3])
            if cutlass.const_expr(S > 4):
                lmax = max_fp32(lmax, shared_scores[4])
            p0 = cute.math.exp(shared_scores[0] - lmax)
            p1 = Float32(0.0)
            p2 = Float32(0.0)
            p3 = Float32(0.0)
            p4 = Float32(0.0)
            if cutlass.const_expr(S > 1):
                p1 = cute.math.exp(shared_scores[1] - lmax)
            if cutlass.const_expr(S > 2):
                p2 = cute.math.exp(shared_scores[2] - lmax)
            if cutlass.const_expr(S > 3):
                p3 = cute.math.exp(shared_scores[3] - lmax)
            if cutlass.const_expr(S > 4):
                p4 = cute.math.exp(shared_scores[4] - lmax)
            tot = p0
            if cutlass.const_expr(S > 1):
                tot = tot + p1
            if cutlass.const_expr(S > 2):
                tot = tot + p2
            if cutlass.const_expr(S > 3):
                tot = tot + p3
            if cutlass.const_expr(S > 4):
                tot = tot + p4
            shared_probs[0] = p0 / tot
            if cutlass.const_expr(S > 1):
                shared_probs[1] = p1 / tot
            if cutlass.const_expr(S > 2):
                shared_probs[2] = p2 / tot
            if cutlass.const_expr(S > 3):
                shared_probs[3] = p3 / tot
            if cutlass.const_expr(S > 4):
                shared_probs[4] = p4 / tot
        cute.arch.barrier()

        # ---- mix for this role: one normalized source value per source
        q0 = shared_probs[0]
        if cutlass.const_expr(S == 2):
            q0 = q0.to(BFloat16).to(Float32)
        n0 = x0 * sInv[0]
        m0 = q0 * n0
        if cutlass.const_expr(S > 2):
            a0 = shared_probs[1]
            n1 = x1 * sInv[1]
            m0 = m0 + a0 * n1
        if cutlass.const_expr(S > 3):
            b0 = shared_probs[2]
            n2 = x2 * sInv[2]
            m0 = m0 + b0 * n2
        if cutlass.const_expr(S > 4):
            c0 = shared_probs[3]
            n3 = x3 * sInv[3]
            m0 = m0 + c0 * n3
        d0 = shared_probs[S - 1]
        if cutlass.const_expr(S == 2):
            d0 = d0.to(BFloat16).to(Float32)
        nc = xc * invc
        m0 = m0 + d0 * nc

        if cutlass.const_expr(conv):
            gs = expand_bf16_words(frg.load(), xshape, nwords)
        else:
            gs = frg.load().to(Float32)
        mm0 = m0 * gs
        pval = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0),
            ADD, threads_in_group=4)
        sRed[S, warp * 8 + lane // 4] = pval
        cute.arch.barrier()
        v = Float32(0.0)
        for _q3 in range(warps * PRED_GROUPS // 32):
            v = v + sRed[S, lane + _q3 * 32]
        io0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM
            + DEFAULT_EPS,
            fastmath=True,
        )
        # Only S=4 rounds the mixed value here (io0 used the unrounded sum of squares); S=5 keeps FP32.
        if cutlass.const_expr(S == 4):
            mm0 = mm0.to(BFloat16).to(Float32)

        out_row = role * M + row
        tO0 = thr.partition_D(cute.local_tile(output_tensor, tl_shape, (out_row, 0)))
        frO0 = cute.make_fragment_like(tO0)
        if cutlass.const_expr(conv):
            gpost = expand_bf16_words(gp0.load(), xshape, nwords)
        else:
            gpost = gp0.load().to(Float32)
        frO0.store((xc + (mm0 * io0) * gpost).to(BFloat16))
        cute.copy(catom, frO0, tO0)

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer, w2p: cute.Pointer,
               stp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               outp: cute.Pointer, M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        viewu = cute.make_layout(((threads, 1), (vecu, nvecu)),
                                 stride=((vecu, 1), (1, vecu * threads)))
        tl_shape = (1, HIDDEN_DIM)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_w1_bits = cute.make_tensor(cute.recast_ptr(w1p, dtype=Uint32),
                                cute.make_layout((W, HIDDEN_DIM // 2), stride=(HIDDEN_DIM // 2, 1)))
        def _u32(p, rows):
            return cute.make_tensor(cute.recast_ptr(p, dtype=Uint32),
                                    cute.make_layout((rows, HIDDEN_DIM // 2), stride=(HIDDEN_DIM // 2, 1)))
        history_0_bits = _u32(h0p, M)
        history_1_bits = _u32(h1p, M)
        history_2_bits = _u32(h2p, M)
        history_3_bits = _u32(h3p, M)
        current_tensor_bits = _u32(curp, M)
        mGru = _u32(grp, 1)
        source_gain_bits = _u32(gsp, 1)
        post_gain_bits = _u32(gpp, R)
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * R, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        kernel(
            history_0,
            history_1,
            history_2,
            history_3,
            current_tensor,
            mGr,
            router_w1,
            router_w1_bits,
            history_0_bits,
            history_1_bits,
            history_2_bits,
            history_3_bits,
            current_tensor_bits,
            mGru,
            source_gain_bits,
            post_gain_bits,
            router_w2,
            static_weight,
            source_gain,
            post_gain,
            output_tensor,
            view,
            viewu,
            tl_shape,
            M,
        ).launch(grid=[M * R, 1, 1], block=[threads, 1, 1], smem=smem_bytes, stream=stream)

    return launch


def _bf16_output_get_role_pred(S, R, threads, vec_override=0, la=0, w1row0=False, early=0, conv=0):
    key = ('role_pred', S, R, threads, vec_override, la, w1row0, early, conv)
    if key not in _bf16_output_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _bf16_output_make_role_pred(S, R, threads, vec_override, la=la, w1row0=w1row0,
                                early=early, conv=conv)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _bf16_output_COMPILED[key] = cute.compile(launch, *([ptr_b] * 12), Int32(1), stream)
    return _bf16_output_COMPILED[key]


class FourOutputBfloatPlan:
    """One prepared invocation of the R=4 role kernel with the exact
    expansion."""

    def __init__(self, current, history, weights, clock):
        self.R, self.S = (int(x) for x in weights['static_weight'].shape)
        self.W = self.S * self.R
        self.x = current.view(-1, HIDDEN_DIM)
        self.M = self.x.shape[0]
        if len(history) != self.S - 1:
            raise ValueError('history length does not match source count')
        hist = [h.view(-1, HIDDEN_DIM) for h in history]
        self.hs = hist + [self.x] * (4 - len(hist))
        dev = self.x.device
        self.buf = torch.empty((self.M * self.R, HIDDEN_DIM), dtype=self.x.dtype, device=dev)
        self.outs = [self.buf[r * self.M:(r + 1) * self.M] for r in range(self.R)]
        self.out4 = self.outs + [self.outs[0]] * (4 - self.R)
        self.gs = weights['source_gain'].contiguous().view(1, HIDDEN_DIM)
        self.gp = weights['post_gain'].contiguous().view(self.R, HIDDEN_DIM)
        self.grn = weights['router_gain'].contiguous().view(1, HIDDEN_DIM)
        self.w1 = weights['router_w1'].contiguous()
        self.w2flat = weights['router_w2'].contiguous().view(-1)
        self.stflat = weights['static_weight'].contiguous().view(-1)
        self.threads = 256
        self.vec = 0
        self.kernel = _bf16_output_get_role_pred(self.S, self.R, self.threads,
                                                 self.vec, early=4, conv=1)
        self._ptr = {}
        self._current = current

    def _p(self, t, dt):
        key = (id(t), dt)
        if key not in self._ptr:
            self._ptr[key] = make_ptr(dt, t.data_ptr())
        return self._ptr[key]

    def __call__(self):
        from cuda.bindings.driver import CUstream
        bf = BFloat16
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        self.kernel(self._p(self.hs[0], bf), self._p(self.hs[1], bf),
                    self._p(self.hs[2], bf), self._p(self.hs[3], bf),
                    self._p(self.x, bf), self._p(self.grn, bf), self._p(self.w1, bf),
                    self._p(self.w2flat, bf), self._p(self.stflat, bf),
                    self._p(self.gs, bf), self._p(self.gp, bf), self._p(self.buf, bf),
                    Int32(self.M), stream)
        return tuple(o.view_as(self._current) for o in self.out4)


_role_split_COMPILED = {}


def _role_split_make_role_pred(S, R, threads=512, vec_override=0):
    vec = vec_override if vec_override else (8 if threads <= 512 else 4)
    nvec = HIDDEN_DIM // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + 1
    slots = nr + W
    rounds = (W + warps - 1) // warps
    srounds = (S + warps - 1) // warps
    inv_slots = ((S + 1 + 1 + 3) // 4) * 4
    smem_bytes = warps * PRED_GROUPS * slots * 4 + (3 * W + W * W) * 4 + inv_slots * 4 + 256

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_tensor: cute.Tensor, view: cute.Layout, tl_shape: cute.Shape, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        row = blk // R
        role = blk - row * R
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * PRED_GROUPS)),
                                    byte_alignment=4)
        sInv = smem.allocate_tensor(Float32, cute.make_layout((inv_slots,)), byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((S,)), byte_alignment=4)
        shared_probs = smem.allocate_tensor(Float32, cute.make_layout((S,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)

        # ---- row-independent statics first: one 16 B LDG per thread each, consumed late
        tSgr = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
        frgr = cute.make_fragment_like(tSgr)
        cute.copy(catom, tSgr, frgr)
        tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom, tSg, frg)
        gp0 = cute.make_fragment_like(tSg)
        cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (role, 0))), gp0)

        # ---- source sums of squares (per-warp partials)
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
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[1, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 3):
            tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fr2 = cute.make_fragment_like(tX_fr2)
            cute.copy(catom, tX_fr2, fr2)
            x2 = fr2.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[2, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 4):
            tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fr3 = cute.make_fragment_like(tX_fr3)
            cute.copy(catom, tX_fr3, fr3)
            x3 = fr3.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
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

        # ---- inverses: current redundant, history source i on warp i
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

        # ---- router: BF16(x*inv*gamma) then column-parallel W1 dots (all W channels:
        #      every score needs every H channel through the dense W2)
        nf = (xc * invc * frgr.load().to(Float32)).to(BFloat16).to(Float32)
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom, tSw, frw)
            pval = cute.arch.warp_reduction(
                (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                     init_val=Float32(0.0),
                                                     reduction_profile=0),
                ADD, threads_in_group=4)
            sRed[nr + w, warp * 8 + lane // 4] = pval
        if tidx < W * W:
            sW2[tidx] = router_w2[tidx].to(Float32)
        cute.arch.barrier()

        # ---- channel w finished by warp w: BF16 -> GELU -> BF16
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

        # ---- W2 GEMV for this role's S score channels
        hv = Float32(0.0)
        if lane < W:
            hv = sH[lane]
        for rd in cutlass.range_constexpr(srounds):
            i = rd * warps + warp
            if i < S:
                w2 = role * S + i
                wv = Float32(0.0)
                if lane < W:
                    wv = sW2[w2 * W + lane]
                shared_scores[i] = cute.arch.warp_reduction(hv * wv, ADD, threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax for this role
        if warp == 0:
            lmax = shared_scores[0]
            if cutlass.const_expr(S > 1):
                lmax = max_fp32(lmax, shared_scores[1])
            if cutlass.const_expr(S > 2):
                lmax = max_fp32(lmax, shared_scores[2])
            if cutlass.const_expr(S > 3):
                lmax = max_fp32(lmax, shared_scores[3])
            if cutlass.const_expr(S > 4):
                lmax = max_fp32(lmax, shared_scores[4])
            p0 = cute.math.exp(shared_scores[0] - lmax)
            p1 = Float32(0.0)
            p2 = Float32(0.0)
            p3 = Float32(0.0)
            p4 = Float32(0.0)
            if cutlass.const_expr(S > 1):
                p1 = cute.math.exp(shared_scores[1] - lmax)
            if cutlass.const_expr(S > 2):
                p2 = cute.math.exp(shared_scores[2] - lmax)
            if cutlass.const_expr(S > 3):
                p3 = cute.math.exp(shared_scores[3] - lmax)
            if cutlass.const_expr(S > 4):
                p4 = cute.math.exp(shared_scores[4] - lmax)
            tot = p0
            if cutlass.const_expr(S > 1):
                tot = tot + p1
            if cutlass.const_expr(S > 2):
                tot = tot + p2
            if cutlass.const_expr(S > 3):
                tot = tot + p3
            if cutlass.const_expr(S > 4):
                tot = tot + p4
            shared_probs[0] = p0 / tot
            if cutlass.const_expr(S > 1):
                shared_probs[1] = p1 / tot
            if cutlass.const_expr(S > 2):
                shared_probs[2] = p2 / tot
            if cutlass.const_expr(S > 3):
                shared_probs[3] = p3 / tot
            if cutlass.const_expr(S > 4):
                shared_probs[4] = p4 / tot
        cute.arch.barrier()

        # ---- mix for this role: one normalized source value per source
        q0 = shared_probs[0]
        if cutlass.const_expr(S == 2):
            q0 = q0.to(BFloat16).to(Float32)
        n0 = x0 * sInv[0]
        m0 = q0 * n0
        if cutlass.const_expr(S > 2):
            a0 = shared_probs[1]
            n1 = x1 * sInv[1]
            m0 = m0 + a0 * n1
        if cutlass.const_expr(S > 3):
            b0 = shared_probs[2]
            n2 = x2 * sInv[2]
            m0 = m0 + b0 * n2
        if cutlass.const_expr(S > 4):
            c0 = shared_probs[3]
            n3 = x3 * sInv[3]
            m0 = m0 + c0 * n3
        d0 = shared_probs[S - 1]
        if cutlass.const_expr(S == 2):
            d0 = d0.to(BFloat16).to(Float32)
        nc = xc * invc
        m0 = m0 + d0 * nc

        gs = frg.load().to(Float32)
        mm0 = m0 * gs
        pval = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0),
            ADD, threads_in_group=4)
        sRed[S, warp * 8 + lane // 4] = pval
        cute.arch.barrier()
        v = Float32(0.0)
        for _q3 in range(warps * PRED_GROUPS // 32):
            v = v + sRed[S, lane + _q3 * 32]
        io0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM
            + DEFAULT_EPS,
            fastmath=True,
        )
        if cutlass.const_expr(S == 4):
            mm0 = mm0.to(BFloat16).to(Float32)

        out_row = role * M + row
        tO0 = thr.partition_D(cute.local_tile(output_tensor, tl_shape, (out_row, 0)))
        frO0 = cute.make_fragment_like(tO0)
        frO0.store((xc + (mm0 * io0) * gp0.load().to(Float32)).to(BFloat16))
        cute.copy(catom, frO0, tO0)

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer, w2p: cute.Pointer,
               stp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               outp: cute.Pointer, M: Int32, stream):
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
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * R, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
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
            output_tensor,
            view,
            tl_shape,
            M,
        ).launch(grid=[M * R, 1, 1], block=[threads, 1, 1], smem=smem_bytes, stream=stream)

    return launch


def _role_split_get_role_pred(S, R, threads, vec_override=0):
    key = ('role_pred', S, R, threads, vec_override)
    if key not in _role_split_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _role_split_make_role_pred(S, R, threads, vec_override)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _role_split_COMPILED[key] = cute.compile(launch, *([ptr_b] * 12), Int32(1), stream)
    return _role_split_COMPILED[key]


def _small_row_threads(S, R):
    return 512 if (S, R) == (5, 4) else 256


def _small_row_vec(S, R):
    # Measured (two independent 8-set sweeps): the 4-element vector width is
    # faster only for (S=3, R=4); every other shape prefers the default width.
    return 4 if (S, R) == (3, 4) else 0


class SmallRowPlan:
    """One prepared invocation of the role-split kernel."""

    def __init__(self, current, history, weights, clock):
        self.R, self.S = (int(x) for x in weights['static_weight'].shape)
        self.W = self.S * self.R
        self.x = current.view(-1, HIDDEN_DIM)
        self.M = self.x.shape[0]
        if len(history) != self.S - 1:
            raise ValueError('history length does not match source count')
        hist = [h.view(-1, HIDDEN_DIM) for h in history]
        self.hs = hist + [self.x] * (4 - len(hist))
        dev = self.x.device
        self.buf = torch.empty((self.M * self.R, HIDDEN_DIM), dtype=self.x.dtype, device=dev)
        self.outs = [self.buf[r * self.M:(r + 1) * self.M] for r in range(self.R)]
        self.out4 = self.outs + [self.outs[0]] * (4 - self.R)
        self.gs = weights['source_gain'].contiguous().view(1, HIDDEN_DIM)
        self.gp = weights['post_gain'].contiguous().view(self.R, HIDDEN_DIM)
        self.grn = weights['router_gain'].contiguous().view(1, HIDDEN_DIM)
        self.w1 = weights['router_w1'].contiguous()
        self.w2flat = weights['router_w2'].contiguous().view(-1)
        self.stflat = weights['static_weight'].contiguous().view(-1)
        self.kernel = _role_split_get_role_pred(self.S, self.R, _small_row_threads(self.S, self.R),
                                                 _small_row_vec(self.S, self.R))
        self._ptr = {}
        self._current = current

    def _p(self, t, dt):
        key = (id(t), dt)
        if key not in self._ptr:
            self._ptr[key] = make_ptr(dt, t.data_ptr())
        return self._ptr[key]

    def __call__(self):
        from cuda.bindings.driver import CUstream
        bf = BFloat16
        stream = torch.cuda.current_stream().cuda_stream
        self.kernel(self._p(self.hs[0], bf), self._p(self.hs[1], bf),
                    self._p(self.hs[2], bf), self._p(self.hs[3], bf),
                    self._p(self.x, bf), self._p(self.grn, bf), self._p(self.w1, bf),
                    self._p(self.w2flat, bf), self._p(self.stflat, bf),
                    self._p(self.gs, bf), self._p(self.gp, bf), self._p(self.buf, bf),
                    Int32(self.M), CUstream(stream))
        return tuple(o.view_as(self._current) for o in self.out4)
