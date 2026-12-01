# Copyright (c) OpenMMLab. All rights reserved.
"""Hopper BF16 Self-MUDD scoring, source mixing and residual writeback."""
from __future__ import annotations

import operator

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
import triton
import triton.language as tl
from cutlass import BFloat16, Float32, Int32, Uint32
from cutlass._mlir.dialects import arith
from cutlass._mlir.dialects import vector as _vector
from cutlass.base_dsl._mlir_helpers import arith as _arith
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import dsl_user_op
from triton.language.extra.cuda import libdevice


def self_mudd(current, history, weights, clock, *, phase='decode', prepare_only=False):
    """读取 history 和当前层 current，返回四个结果。段末算一份，四路共享。

    对照 reference.py 阅读下面的融合计算：
      sources = (*history, current)                       # 当前层也是一个来源
      probs   = route_probs(current, inverse_rms(current), weights, weights["static_weight"])
      mixed   = mix(sources, probs, weights, ...)         # 每路自己给各来源分配权重
      streams = tuple((current.float() + update).to(current.dtype) for update in mixed)
    current 的逆 RMS 在 Self 内计算。router_w1 → GELU → router_w2 打分，
    加 static_weight 后沿来源维 softmax。每份来源用自己的逆 RMS 做归一化。
    两来源：概率先舍入 BF16 再参与混合。四来源：先从加权和算逆 RMS，
    再舍入加权和，并用先前算出的逆 RMS 和 post_norm 完成输出归一化。
    streams 中每一路都加回同一个 current；段末返回同一结果的四个引用。
    下面的 plan 用冻结的 GPU 内核执行这套数学。普通调用直接返回 streams；
    测速器通过 prepare_only 先准备权重和输出，再重复执行同一份计划。
    """
    # 来源数包含 current，比如 S=3 表示两份 history 加一份 current。
    # output_count 表示实际计算一份或四份；调用方始终收到四个返回位置。
    row_count = current.shape[0]
    output_count, source_count = weights['static_weight'].shape

    # 连续张量直接读。带行间隔的张量只分配一次连续缓冲，每次执行前刷新。
    # 同一 plan 绑定输入地址。Graph 回放会重新执行下面的 copy_，读取本次激活；调用者换张量地址后应重新 prepare。
    copies_before_run = []
    kernel_inputs = []
    for source in (current, *history):
        if source.is_contiguous() and source.data_ptr() % 16 == 0:
            kernel_inputs.append(source)
        else:
            buffer = torch.empty(source.shape, dtype=source.dtype, device=source.device)
            copies_before_run.append((source, buffer))
            kernel_inputs.append(buffer)
    kernel_current, *kernel_history = kernel_inputs
    kernel_history = tuple(kernel_history)

    # 132 是冻结版用来选择并行策略的阈值；下面按一次实际算几份输出来分。
    # 先按 M×R 判断是否有足够的行与角色并行；超过 132 优先走大行数计划，后面的特化只处理其余输入。
    if row_count * output_count > 132:
        inputs = dict(current=kernel_current, history=kernel_history, weights=weights, clock=clock)
        # 例如 M256/S3/R4 由 inner 逐行融合；M1024/S3/R4 则分开发射 router 和 mix。
        plan = LargeRowPlan(prepare_large_row_inputs('self_mudd', inputs), weights['prefill_layout'])
    elif output_count == 4 and source_count >= 4:
        # 小行数、普通层 S4/S5：每块生成一路；成对加载的 BF16 值精确展开为 FP32 后参与计算。
        plan = FourOutputBfloatPlan(kernel_current, kernel_history, weights, clock)
    elif output_count == 4:
        # 这两种三来源 decode 形状，一个线程块同时负责两路输出。
        pair_outputs = phase == 'decode' and source_count == 3 and (
            row_count == 32 or (clock == 'concept' and row_count == 8)
        )
        # decode 的 S3/R4 在 M32（两种 clock）或 concept M8 时每块写相邻两路；其余 S2/S3 每块写一路。
        plan = FourOutputPlan(kernel_current, kernel_history, weights, clock,
                              roles_per_cta=2 if pair_outputs else 1)
    elif output_count == 1 and source_count >= 5:
        # 合法的五来源段末：每行仅一路。先取 W1，待 current 的逆 RMS 就绪就开始投影。
        # 段末 R=1 只为一份结果排线程和发射内核；四个返回位置复用该结果，避免整行向量的重复计算和复制。
        plan = SingleOutputPrefetchPlan(kernel_current, kernel_history, weights, clock, early=True)
    else:
        # 合法的剩余小形状是 text S3 段末：每行一块算一份，四个返回位置共用这一份存储。
        plan = SmallRowPlan(kernel_current, kernel_history, weights, clock)

    # 保留原版热路径：连续输入直接调用 plan。输出别名由同一个冻结内核计划生成。
    if copies_before_run:
        def run():
            for source, buffer in copies_before_run:
                buffer.copy_(source)
            return plan()
    else:
        run = plan
    return run if prepare_only else run()


# CuTe 标量兼容及设备实现
@dsl_user_op
def _max_fp32(a, b, *, loc=None, ip=None):
    left = cutlass.Float32(a).ir_value(loc=loc, ip=ip)
    right = cutlass.Float32(b).ir_value(loc=loc, ip=ip)
    return cutlass.Float32(arith.maxnumf(left, right, loc=loc, ip=ip))


@dsl_user_op
def _min_i32(a, b, *, loc=None, ip=None):
    """Integer min for row-coordinate clamps (CuTe 4.7 ``cute.math.min`` on
    ints)."""
    left = cutlass.Int32(a).ir_value(loc=loc, ip=ip)
    right = cutlass.Int32(b).ir_value(loc=loc, ip=ip)
    return cutlass.Int32(arith.minsi(left, right, loc=loc, ip=ip))


_paired_output_D = 4096


def _paired_output_env_int(name, default):
    return default


def _paired_output_threads(S, R):
    if (S, R) == (5, 4):
        return _paired_output_env_int('R4_S5T', 256)
    return 256


def _paired_output_vec(S, R):
    if (S, R) == (5, 4):
        return _paired_output_env_int('R4_S5VEC', 0)
    return 4 if (S, R) == (3, 4) else 0


_paired_output_COMPILED = {}


_cute_D = 4096


_paired_output_D = _cute_D


_paired_output_PRED = 8


_cute_ADD = operator.add


_paired_output_ADD = _cute_ADD


_cute_EPS = 1e-6


_paired_output_EPS = _cute_EPS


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
    nvec = _paired_output_D // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + roles_per_cta
    slots = nr + W
    rounds = (W + warps - 1) // warps
    srounds = (S + warps - 1) // warps
    inv_slots = ((S + 1 + 1 + 3) // 4) * 4
    score_slots = S * roles_per_cta
    smem_bytes = (warps * _paired_output_PRED * slots + 3 * W + W * W + inv_slots) * 4 + 256

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_tensor: cute.Tensor, view: cute.Layout, tl_shape: cute.Shape, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        # 三来源普通层的双输出块：M8/S3/R4 从每行 4 块变成 2 块。
        # 同块两路共用来源片段、逆 RMS 和 W1 隐层，W2 分数与写回按路区分。
        groups = R // roles_per_cta
        row = blk // groups
        role = (blk - row * groups) * roles_per_cta
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _paired_output_PRED)),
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
                _paired_output_ADD, threads_in_group=4)
            sRed[0, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 2):
                tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
                fr1 = cute.make_fragment_like(tX_fr1)
                cute.copy(catom, tX_fr1, fr1)
                x1 = fr1.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    _paired_output_ADD, threads_in_group=4)
                sRed[1, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 3):
                tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
                fr2 = cute.make_fragment_like(tX_fr2)
                cute.copy(catom, tX_fr2, fr2)
                x2 = fr2.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    _paired_output_ADD, threads_in_group=4)
                sRed[2, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 4):
                tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
                fr3 = cute.make_fragment_like(tX_fr3)
                cute.copy(catom, tX_fr3, fr3)
                x3 = fr3.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    _paired_output_ADD, threads_in_group=4)
                sRed[3, warp * 8 + lane // 4] = pval
        tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        cute.copy(catom, tX_frc, frc)
        xc = frc.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _paired_output_ADD, threads_in_group=4)
        sRed[S - 1, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- inverses: current redundant, history source i on warp i
        v = Float32(0.0)
        for _q0 in range(warps * _paired_output_PRED // 32):
            v = v + sRed[S - 1, lane + _q0 * 32]
        invc = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _paired_output_ADD, threads_in_group=32) / _paired_output_D
            + _paired_output_EPS,
            fastmath=True,
        )
        if cutlass.const_expr(S > 1 and early == 0):
            if warp < S - 1:
                vh = Float32(0.0)
                for _q1 in range(warps * _paired_output_PRED // 32):
                    vh = vh + sRed[warp, lane + _q1 * 32]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, _paired_output_ADD, threads_in_group=32) / _paired_output_D
                    + _paired_output_EPS,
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
                    _paired_output_ADD, threads_in_group=4)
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
                    _paired_output_ADD, threads_in_group=4)
                sRed[nr + ww, warp * 8 + lane // 4] = pval
            tX_fr0 = thr.partition_S(cute.local_tile(history_0, tl_shape, (row, 0)))
            fr0 = cute.make_fragment_like(tX_fr0)
            cute.copy(catom, tX_fr0, fr0)
            x0 = fr0.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
                _paired_output_ADD, threads_in_group=4)
            sRed[0, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 2):
                tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
                fr1 = cute.make_fragment_like(tX_fr1)
                cute.copy(catom, tX_fr1, fr1)
                x1 = fr1.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    _paired_output_ADD, threads_in_group=4)
                sRed[1, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 3):
                tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
                fr2 = cute.make_fragment_like(tX_fr2)
                cute.copy(catom, tX_fr2, fr2)
                x2 = fr2.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    _paired_output_ADD, threads_in_group=4)
                sRed[2, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 4):
                tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
                fr3 = cute.make_fragment_like(tX_fr3)
                cute.copy(catom, tX_fr3, fr3)
                x3 = fr3.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    _paired_output_ADD, threads_in_group=4)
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
                    _paired_output_ADD, threads_in_group=4)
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
                    _paired_output_ADD, threads_in_group=4)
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
                    for _q4 in range(warps * _paired_output_PRED // 32):
                        vh = vh + sRed[warp, lane + _q4 * 32]
                    sInv[warp] = cute.math.rsqrt(
                        cute.arch.warp_reduction(vh, _paired_output_ADD, threads_in_group=32)
                        / _paired_output_D
                        + _paired_output_EPS,
                        fastmath=True,
                    )

        # ---- channel w finished by warp w: BF16 -> GELU -> BF16
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                v = Float32(0.0)
                for _q2 in range(warps * _paired_output_PRED // 32):
                    v = v + sRed[nr + w, lane + _q2 * 32]
                h1 = cute.arch.warp_reduction(v, _paired_output_ADD, threads_in_group=32).to(BFloat16).to(
                    Float32)
                sH[w] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
        cute.arch.barrier()

        # S3/R4 双输出：六个 W2 分数共用同一个 W1/GELU 向量，两套 softmax 和两个输出 RMS 分开做。
        # 第二路沿用本块的公共投影；用相邻角色的参数计算自己的来源概率与输出归一化，写入独立输出切片。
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
                    hv * wv, _paired_output_ADD, threads_in_group=32
                ).to(BFloat16).to(Float32) + static_weight[channel].to(Float32)
            cute.arch.barrier()

            if warp < roles_per_cta:
                i = warp * S
                score0 = shared_scores[i]
                score1 = shared_scores[i + 1]
                score2 = shared_scores[i + 2]
                maximum = _max_fp32(_max_fp32(score0, score1), score2)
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
                    _paired_output_ADD, threads_in_group=4)
                sRed[S + j, warp * _paired_output_PRED + lane // 4] = partial
            cute.arch.barrier()

            for j in cutlass.range_constexpr(roles_per_cta):
                v = Float32(0.0)
                for k in range(warps * _paired_output_PRED // 32):
                    v = v + sRed[S + j, lane + k * 32]
                inv = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _paired_output_ADD, threads_in_group=32) / _paired_output_D
                    + _paired_output_EPS,
                    fastmath=True,
                )
                gp = gp0 if cutlass.const_expr(j == 0) else gp1
                out_row = (role + j) * M + row
                dst = thr.partition_D(cute.local_tile(output_tensor, tl_shape, (out_row, 0)))
                out = cute.make_fragment_like(dst)
                out.store((xc + (mixed[j] * inv) * gp.load().to(Float32)).to(BFloat16))
                cute.copy(catom, out, dst)
        else:
            # 每块一路：只算该角色的 S 个分数，混合后加回 current，写本角色的输出行。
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
                    shared_scores[i] = cute.arch.warp_reduction(hv * wv, _paired_output_ADD, threads_in_group=32).to(
                        BFloat16).to(Float32) + static_weight[w2].to(Float32)
            cute.arch.barrier()

            # ---- softmax for this role
            if warp == 0:
                lmax = shared_scores[0]
                if cutlass.const_expr(S > 1):
                    lmax = _max_fp32(lmax, shared_scores[1])
                if cutlass.const_expr(S > 2):
                    lmax = _max_fp32(lmax, shared_scores[2])
                if cutlass.const_expr(S > 3):
                    lmax = _max_fp32(lmax, shared_scores[3])
                if cutlass.const_expr(S > 4):
                    lmax = _max_fp32(lmax, shared_scores[4])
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
            # 双来源的概率先舍入到 BF16 再乘来源向量；最后一个来源 current 的概率也遵守同一边界。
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
                _paired_output_ADD, threads_in_group=4)
            sRed[S, warp * 8 + lane // 4] = pval
            cute.arch.barrier()
            v = Float32(0.0)
            for _q3 in range(warps * _paired_output_PRED // 32):
                v = v + sRed[S, lane + _q3 * 32]
            io0 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _paired_output_ADD, threads_in_group=32) / _paired_output_D
                + _paired_output_EPS,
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
        tl_shape = (1, _paired_output_D)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _paired_output_D), stride=(_paired_output_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _paired_output_D), stride=(_paired_output_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _paired_output_D), stride=(_paired_output_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _paired_output_D), stride=(_paired_output_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _paired_output_D), stride=(_paired_output_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _paired_output_D), stride=(_paired_output_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _paired_output_D), stride=(_paired_output_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _paired_output_D), stride=(_paired_output_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _paired_output_D), stride=(_paired_output_D, 1)))
        output_tensor = cute.make_tensor(
            outp, cute.make_layout((M * R, _paired_output_D), stride=(_paired_output_D, 1))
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
        self.x = current.view(-1, _paired_output_D)
        self.M = self.x.shape[0]
        if len(history) != self.S - 1:
            raise ValueError('history length does not match source count')
        hist = [h.view(-1, _paired_output_D) for h in history]
        self.hs = hist + [self.x] * (4 - len(hist))
        dev = self.x.device
        # 普通层把四路输出放在一个大缓冲的四段；每段 M 行，各自写回。调用者若要跨调用保留结果，应在下次调用前复制。
        self.buf = torch.empty((self.M * self.R, _paired_output_D), dtype=self.x.dtype, device=dev)
        self.outs = [self.buf[r * self.M:(r + 1) * self.M] for r in range(self.R)]
        self.out4 = self.outs + [self.outs[0]] * (4 - self.R)
        # 以下增益只依赖本层权重，可以在 prepare 时算一次。每个 token 的逆 RMS 与路由概率仍从当次输入计算。
        self.gs = weights['source_gain'].contiguous().view(1, _paired_output_D)
        self.gp = weights['post_gain'].contiguous().view(self.R, _paired_output_D)
        self.grn = weights['router_gain'].contiguous().view(1, _paired_output_D)
        self.w1 = weights['router_w1'].contiguous()
        self.w2flat = weights['router_w2'].contiguous().view(-1)
        self.stflat = weights['static_weight'].contiguous().view(-1)
        self.threads = _paired_output_threads(self.S, self.R)
        self.vec = _paired_output_vec(self.S, self.R)
        self.la = _paired_output_env_int('R4_PF', 0)
        self.early = _paired_output_env_int('R4_EARLY', 4)
        self.w1row0 = bool(_paired_output_env_int('R4_W1ROW0', 0))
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


_single_output_D = 4096


_single_output_COMPILED = {}


_single_output_D = _cute_D


_single_output_PRED = 8


_single_output_ADD = _cute_ADD


_single_output_EPS = _cute_EPS


def _single_output_make_role_pred(S, R, threads=512, vec_override=0, merge=False, probe='', early=False):
    vec = vec_override if vec_override else (8 if threads <= 512 else 4)
    nvec = _single_output_D // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + 1
    slots = nr + W
    rounds = (W + warps - 1) // warps
    srounds = (S + warps - 1) // warps
    inv_slots = ((S + 1 + 1 + 3) // 4) * 4
    smem_bytes = warps * _single_output_PRED * slots * 4 + (3 * W + W * W) * 4 + inv_slots * 4 + 256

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
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _single_output_PRED)),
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
                _single_output_ADD, threads_in_group=4)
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
                    _single_output_ADD, threads_in_group=4)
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
                    _single_output_ADD, threads_in_group=4)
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
                    _single_output_ADD, threads_in_group=4)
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
            _single_output_ADD, threads_in_group=4)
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
                    _single_output_ADD, threads_in_group=4)
                sRed[nr + w, warp * 8 + lane // 4] = pval
            if tidx < W * W:
                sW2[tidx] = router_w2[tidx].to(Float32)
        cute.arch.barrier()

        # ---- inverses: current redundant, history source i on warp i
        v = Float32(0.0)
        for _q0 in range(warps * _single_output_PRED // 32):
            v = v + sRed[S - 1, lane + _q0 * 32]
        invc = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _single_output_ADD, threads_in_group=32) / _single_output_D
            + _single_output_EPS,
            fastmath=True,
        )
        if cutlass.const_expr(S > 1 and not early):
            if warp < S - 1:
                vh = Float32(0.0)
                for _q1 in range(warps * _single_output_PRED // 32):
                    vh = vh + sRed[warp, lane + _q1 * 32]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, _single_output_ADD, threads_in_group=32) / _single_output_D
                    + _single_output_EPS,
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
                    _single_output_ADD, threads_in_group=4)
                sRed[nr + 0, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(W > 1):
                    pval = cute.arch.warp_reduction(
                        (nf * fw1.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                             init_val=Float32(0.0),
                                                             reduction_profile=0),
                        _single_output_ADD, threads_in_group=4)
                    sRed[nr + 1, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(W > 2):
                    pval = cute.arch.warp_reduction(
                        (nf * fw2.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                             init_val=Float32(0.0),
                                                             reduction_profile=0),
                        _single_output_ADD, threads_in_group=4)
                    sRed[nr + 2, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(W > 3):
                    pval = cute.arch.warp_reduction(
                        (nf * fw3.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                             init_val=Float32(0.0),
                                                             reduction_profile=0),
                        _single_output_ADD, threads_in_group=4)
                    sRed[nr + 3, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(W > 4):
                    pval = cute.arch.warp_reduction(
                        (nf * fw4.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                             init_val=Float32(0.0),
                                                             reduction_profile=0),
                        _single_output_ADD, threads_in_group=4)
                    sRed[nr + 4, warp * 8 + lane // 4] = pval
                pval = cute.arch.warp_reduction(
                    (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    _single_output_ADD, threads_in_group=4)
                sRed[0, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(S > 2):
                    pval = cute.arch.warp_reduction(
                        (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                         reduction_profile=0),
                        _single_output_ADD, threads_in_group=4)
                    sRed[1, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(S > 3):
                    pval = cute.arch.warp_reduction(
                        (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                         reduction_profile=0),
                        _single_output_ADD, threads_in_group=4)
                    sRed[2, warp * 8 + lane // 4] = pval
                if cutlass.const_expr(S > 4):
                    pval = cute.arch.warp_reduction(
                        (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                         reduction_profile=0),
                        _single_output_ADD, threads_in_group=4)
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
                        _single_output_ADD, threads_in_group=4)
                    sRed[nr + w, warp * 8 + lane // 4] = pval
            if tidx < W * W:
                sW2[tidx] = router_w2[tidx].to(Float32)
            cute.arch.barrier()
        if cutlass.const_expr(early):
            if cutlass.const_expr(S > 1):
                if warp < S - 1:
                    vh = Float32(0.0)
                    for _q4 in range(warps * _single_output_PRED // 32):
                        vh = vh + sRed[warp, lane + _q4 * 32]
                    sInv[warp] = cute.math.rsqrt(
                        cute.arch.warp_reduction(vh, _single_output_ADD, threads_in_group=32)
                        / _single_output_D
                        + _single_output_EPS,
                        fastmath=True,
                    )

        # ---- channel w finished by warp w: BF16 -> GELU -> BF16
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                v = Float32(0.0)
                for _q2 in range(warps * _single_output_PRED // 32):
                    v = v + sRed[nr + w, lane + _q2 * 32]
                h1 = cute.arch.warp_reduction(v, _single_output_ADD, threads_in_group=32)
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
                shared_scores[i] = cute.arch.warp_reduction(hv * wv, _single_output_ADD, threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax for this role
        if warp == 0:
            lmax = shared_scores[0]
            if cutlass.const_expr(S > 1):
                lmax = _max_fp32(lmax, shared_scores[1])
            if cutlass.const_expr(S > 2):
                lmax = _max_fp32(lmax, shared_scores[2])
            if cutlass.const_expr(S > 3):
                lmax = _max_fp32(lmax, shared_scores[3])
            if cutlass.const_expr(S > 4):
                lmax = _max_fp32(lmax, shared_scores[4])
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
            _single_output_ADD, threads_in_group=4)
        sRed[S, warp * 8 + lane // 4] = pval
        cute.arch.barrier()
        v = Float32(0.0)
        for _q3 in range(warps * _single_output_PRED // 32):
            v = v + sRed[S, lane + _q3 * 32]
        io0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _single_output_ADD, threads_in_group=32) / _single_output_D
            + _single_output_EPS,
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
        tl_shape = (1, _single_output_D)
        src_stride = (0, 1) if probe == 'srcrow0' else (_single_output_D, 1)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _single_output_D), stride=src_stride))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _single_output_D), stride=src_stride))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _single_output_D), stride=src_stride))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _single_output_D), stride=src_stride))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _single_output_D), stride=src_stride))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _single_output_D), stride=(_single_output_D, 1)))
        w1_stride = (0, 1) if probe == 'w1row0' else (_single_output_D, 1)
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _single_output_D), stride=w1_stride))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _single_output_D), stride=(_single_output_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _single_output_D), stride=(_single_output_D, 1)))
        output_tensor = cute.make_tensor(
            outp, cute.make_layout((M * R, _single_output_D), stride=(_single_output_D, 1))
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
        self.x = current.view(-1, _single_output_D)
        self.M = self.x.shape[0]
        if len(history) != self.S - 1:
            raise ValueError('history length does not match source count')
        hist = [h.view(-1, _single_output_D) for h in history]
        self.hs = hist + [self.x] * (4 - len(hist))
        dev = self.x.device
        self.buf = torch.empty((self.M * self.R, _single_output_D), dtype=self.x.dtype, device=dev)
        self.outs = [self.buf[r * self.M:(r + 1) * self.M] for r in range(self.R)]
        self.out4 = self.outs + [self.outs[0]] * (4 - self.R)
        self.gs = weights['source_gain'].contiguous().view(1, _single_output_D)
        self.gp = weights['post_gain'].contiguous().view(self.R, _single_output_D)
        self.grn = weights['router_gain'].contiguous().view(1, _single_output_D)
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


_four_output_D = 4096


_bf16_output_COMPILED = {}


_bf16_output_D = _cute_D


_bf16_output_PRED = 8


def _bf16_output_tbitcast(t, dtype):
    """Element-wise bit reinterpretation of a TensorSSA (same total width)."""
    return cute.TensorSSA(_arith.bitcast(t.ir_value(), dtype.mlir_type), t.shape, dtype)


def _bf16_output_expand_bf16_words(u, shape, nwords):
    """Exact BF16->FP32 expansion from packed 32-bit words.

    ``u`` holds two BF16 values per word as a Uint32 TensorSSA of ``nwords``
    elements; the result is a Float32 TensorSSA of ``2*nwords`` elements in the
    same memory order (word k -> elements 2k, 2k+1).  One shift for the low half
    and one mask for the high half replace the compiler's per-element sequence.
    """
    lo = _bf16_output_tbitcast(u << 16, Float32)
    hi = _bf16_output_tbitcast(u & Uint32(0xFFFF0000), Float32)
    mask = [i // 2 + (i % 2) * nwords for i in range(2 * nwords)]
    return cute.TensorSSA(_vector.shuffle(lo.ir_value(), hi.ir_value(), mask),
                          shape, Float32)


_bf16_output_ADD = _cute_ADD


_bf16_output_EPS = _cute_EPS


def _bf16_output_make_role_pred(S, R, threads=512, vec_override=0, la=0, w1row0=False, early=0, conv=0):
    """Role-split kernel with experimental knobs.

    la     router register lookahead depth (0 = parent code, no prefetch);
    early  prefetch this many W1 rows before the source phase and run the router
           right after the current-row inverse; history sums move behind the dots;
    w1row0 timing-only probe: every router channel reads W1 row 0 (wrong outputs);
    the sW2 initialisation is always looped so W*W > threads works (S=5 @ 256).
    """
    vec = vec_override if vec_override else (8 if threads <= 512 else 4)
    nvec = _bf16_output_D // (threads * vec)
    vecu = vec // 2
    nvecu = (_bf16_output_D // 2) // (threads * vecu)
    nwords = vec * nvec // 2
    warps = threads // 32
    W = S * R
    nr = S + 1
    slots = nr + W
    rounds = (W + warps - 1) // warps
    srounds = (S + warps - 1) // warps
    inv_slots = ((S + 1 + 1 + 3) // 4) * 4
    smem_bytes = warps * _bf16_output_PRED * slots * 4 + (3 * W + W * W) * 4 + inv_slots * 4 + 256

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
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _bf16_output_PRED)),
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
                x0 = _bf16_output_expand_bf16_words(fr0.load(), xshape, nwords)
            else:
                cute.copy(catom, tX_fr0, fr0)
                x0 = fr0.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
                _bf16_output_ADD, threads_in_group=4)
            sRed[0, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 2):
                if cutlass.const_expr(conv):
                    tX_fr1 = thr_u.partition_S(cute.local_tile(history_1_bits, tl_shape, (row, 0)))
                else:
                    tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
                fr1 = cute.make_fragment_like(tX_fr1)
                if cutlass.const_expr(conv):
                    cute.copy(catom_u, tX_fr1, fr1)
                    x1 = _bf16_output_expand_bf16_words(fr1.load(), xshape, nwords)
                else:
                    cute.copy(catom, tX_fr1, fr1)
                    x1 = fr1.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    _bf16_output_ADD, threads_in_group=4)
                sRed[1, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 3):
                if cutlass.const_expr(conv):
                    tX_fr2 = thr_u.partition_S(cute.local_tile(history_2_bits, tl_shape, (row, 0)))
                else:
                    tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
                fr2 = cute.make_fragment_like(tX_fr2)
                if cutlass.const_expr(conv):
                    cute.copy(catom_u, tX_fr2, fr2)
                    x2 = _bf16_output_expand_bf16_words(fr2.load(), xshape, nwords)
                else:
                    cute.copy(catom, tX_fr2, fr2)
                    x2 = fr2.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    _bf16_output_ADD, threads_in_group=4)
                sRed[2, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 4):
                if cutlass.const_expr(conv):
                    tX_fr3 = thr_u.partition_S(cute.local_tile(history_3_bits, tl_shape, (row, 0)))
                else:
                    tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
                fr3 = cute.make_fragment_like(tX_fr3)
                if cutlass.const_expr(conv):
                    cute.copy(catom_u, tX_fr3, fr3)
                    x3 = _bf16_output_expand_bf16_words(fr3.load(), xshape, nwords)
                else:
                    cute.copy(catom, tX_fr3, fr3)
                    x3 = fr3.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    _bf16_output_ADD, threads_in_group=4)
                sRed[3, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(conv):
            tX_frc = thr_u.partition_S(cute.local_tile(current_tensor_bits, tl_shape, (row, 0)))
        else:
            tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        if cutlass.const_expr(conv):
            cute.copy(catom_u, tX_frc, frc)
            xc = _bf16_output_expand_bf16_words(frc.load(), xshape, nwords)
        else:
            cute.copy(catom, tX_frc, frc)
            xc = frc.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _bf16_output_ADD, threads_in_group=4)
        sRed[S - 1, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- inverses: current redundant, history source i on warp i
        v = Float32(0.0)
        for _q0 in range(warps * _bf16_output_PRED // 32):
            v = v + sRed[S - 1, lane + _q0 * 32]
        invc = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _bf16_output_ADD, threads_in_group=32) / _bf16_output_D
            + _bf16_output_EPS,
            fastmath=True,
        )
        if cutlass.const_expr(S > 1 and early == 0):
            if warp < S - 1:
                vh = Float32(0.0)
                for _q1 in range(warps * _bf16_output_PRED // 32):
                    vh = vh + sRed[warp, lane + _q1 * 32]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, _bf16_output_ADD, threads_in_group=32) / _bf16_output_D
                    + _bf16_output_EPS,
                    fastmath=True,
                )

        # ---- router: BF16(x*inv*gamma) then column-parallel W1 dots (all W channels:
        #      every score needs every H channel through the dense W2)
        if cutlass.const_expr(conv):
            nf = (xc * invc * _bf16_output_expand_bf16_words(frgr.load(), xshape, nwords)).to(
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
                    wvx = _bf16_output_expand_bf16_words(fws[w].load(), nf.shape, nwords)
                else:
                    wvx = fws[w].load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (nf * wvx).reduce(
                        cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                    _bf16_output_ADD, threads_in_group=4)
                sRed[nr + w, warp * 8 + lane // 4] = pval
            for w in cutlass.range_constexpr(W - epf):
                ww = epf + w
                if cutlass.const_expr(conv):
                    tSw = thr_u.partition_S(cute.local_tile(router_w1_bits, tl_shape, (ww, 0)))
                    frw = cute.make_fragment_like(tSw)
                    cute.copy(catom_u, tSw, frw)
                    wvx = _bf16_output_expand_bf16_words(frw.load(), nf.shape, nwords)
                else:
                    tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (ww, 0)))
                    frw = cute.make_fragment_like(tSw)
                    cute.copy(catom, tSw, frw)
                    wvx = frw.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (nf * wvx).reduce(cute.ReductionOp.ADD,
                                     init_val=Float32(0.0),
                                     reduction_profile=0),
                    _bf16_output_ADD, threads_in_group=4)
                sRed[nr + ww, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(conv):
                tX_fr0 = thr_u.partition_S(cute.local_tile(history_0_bits, tl_shape, (row, 0)))
            else:
                tX_fr0 = thr.partition_S(cute.local_tile(history_0, tl_shape, (row, 0)))
            fr0 = cute.make_fragment_like(tX_fr0)
            if cutlass.const_expr(conv):
                cute.copy(catom_u, tX_fr0, fr0)
                x0 = _bf16_output_expand_bf16_words(fr0.load(), xshape, nwords)
            else:
                cute.copy(catom, tX_fr0, fr0)
                x0 = fr0.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
                _bf16_output_ADD, threads_in_group=4)
            sRed[0, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 2):
                tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
                fr1 = cute.make_fragment_like(tX_fr1)
                cute.copy(catom, tX_fr1, fr1)
                x1 = fr1.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    _bf16_output_ADD, threads_in_group=4)
                sRed[1, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 3):
                tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
                fr2 = cute.make_fragment_like(tX_fr2)
                cute.copy(catom, tX_fr2, fr2)
                x2 = fr2.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    _bf16_output_ADD, threads_in_group=4)
                sRed[2, warp * 8 + lane // 4] = pval
            if cutlass.const_expr(S > 4):
                tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
                fr3 = cute.make_fragment_like(tX_fr3)
                cute.copy(catom, tX_fr3, fr3)
                x3 = fr3.load().to(Float32)
                pval = cute.arch.warp_reduction(
                    (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0),
                    _bf16_output_ADD, threads_in_group=4)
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
                    _bf16_output_ADD, threads_in_group=4)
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
                    _bf16_output_ADD, threads_in_group=4)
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
                    for _q4 in range(warps * _bf16_output_PRED // 32):
                        vh = vh + sRed[warp, lane + _q4 * 32]
                    sInv[warp] = cute.math.rsqrt(
                        cute.arch.warp_reduction(vh, _bf16_output_ADD, threads_in_group=32) / _bf16_output_D
                        + _bf16_output_EPS,
                        fastmath=True,
                    )

        # ---- channel w finished by warp w: BF16 -> GELU -> BF16
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                v = Float32(0.0)
                for _q2 in range(warps * _bf16_output_PRED // 32):
                    v = v + sRed[nr + w, lane + _q2 * 32]
                h1 = cute.arch.warp_reduction(v, _bf16_output_ADD, threads_in_group=32).to(BFloat16).to(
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
                shared_scores[i] = cute.arch.warp_reduction(hv * wv, _bf16_output_ADD, threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax for this role
        if warp == 0:
            lmax = shared_scores[0]
            if cutlass.const_expr(S > 1):
                lmax = _max_fp32(lmax, shared_scores[1])
            if cutlass.const_expr(S > 2):
                lmax = _max_fp32(lmax, shared_scores[2])
            if cutlass.const_expr(S > 3):
                lmax = _max_fp32(lmax, shared_scores[3])
            if cutlass.const_expr(S > 4):
                lmax = _max_fp32(lmax, shared_scores[4])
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
            gs = _bf16_output_expand_bf16_words(frg.load(), xshape, nwords)
        else:
            gs = frg.load().to(Float32)
        mm0 = m0 * gs
        pval = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0),
            _bf16_output_ADD, threads_in_group=4)
        sRed[S, warp * 8 + lane // 4] = pval
        cute.arch.barrier()
        v = Float32(0.0)
        for _q3 in range(warps * _bf16_output_PRED // 32):
            v = v + sRed[S, lane + _q3 * 32]
        io0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _bf16_output_ADD, threads_in_group=32) / _bf16_output_D
            + _bf16_output_EPS,
            fastmath=True,
        )
        # 只有 S4 在此舍入混合值；上面求 io0 用的是舍入前的平方和，S5 直接保留 FP32 混合值。
        if cutlass.const_expr(S == 4):
            mm0 = mm0.to(BFloat16).to(Float32)

        out_row = role * M + row
        tO0 = thr.partition_D(cute.local_tile(output_tensor, tl_shape, (out_row, 0)))
        frO0 = cute.make_fragment_like(tO0)
        if cutlass.const_expr(conv):
            gpost = _bf16_output_expand_bf16_words(gp0.load(), xshape, nwords)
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
        tl_shape = (1, _bf16_output_D)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _bf16_output_D), stride=(_bf16_output_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _bf16_output_D), stride=(_bf16_output_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _bf16_output_D), stride=(_bf16_output_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _bf16_output_D), stride=(_bf16_output_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _bf16_output_D), stride=(_bf16_output_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _bf16_output_D), stride=(_bf16_output_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _bf16_output_D), stride=(_bf16_output_D, 1)))
        router_w1_bits = cute.make_tensor(cute.recast_ptr(w1p, dtype=Uint32),
                                cute.make_layout((W, _bf16_output_D // 2), stride=(_bf16_output_D // 2, 1)))
        def _u32(p, rows):
            return cute.make_tensor(cute.recast_ptr(p, dtype=Uint32),
                                    cute.make_layout((rows, _bf16_output_D // 2), stride=(_bf16_output_D // 2, 1)))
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
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _bf16_output_D), stride=(_bf16_output_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _bf16_output_D), stride=(_bf16_output_D, 1)))
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * R, _bf16_output_D), stride=(_bf16_output_D, 1)))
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
        self.x = current.view(-1, _four_output_D)
        self.M = self.x.shape[0]
        if len(history) != self.S - 1:
            raise ValueError('history length does not match source count')
        hist = [h.view(-1, _four_output_D) for h in history]
        self.hs = hist + [self.x] * (4 - len(hist))
        dev = self.x.device
        self.buf = torch.empty((self.M * self.R, _four_output_D), dtype=self.x.dtype, device=dev)
        self.outs = [self.buf[r * self.M:(r + 1) * self.M] for r in range(self.R)]
        self.out4 = self.outs + [self.outs[0]] * (4 - self.R)
        self.gs = weights['source_gain'].contiguous().view(1, _four_output_D)
        self.gp = weights['post_gain'].contiguous().view(self.R, _four_output_D)
        self.grn = weights['router_gain'].contiguous().view(1, _four_output_D)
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


_small_row_D = 4096


_role_split_COMPILED = {}


_role_split_D = _cute_D


_role_split_PRED = 8


_role_split_ADD = _cute_ADD


_role_split_EPS = _cute_EPS


def _role_split_make_role_pred(S, R, threads=512, vec_override=0):
    vec = vec_override if vec_override else (8 if threads <= 512 else 4)
    nvec = _role_split_D // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + 1
    slots = nr + W
    rounds = (W + warps - 1) // warps
    srounds = (S + warps - 1) // warps
    inv_slots = ((S + 1 + 1 + 3) // 4) * 4
    smem_bytes = warps * _role_split_PRED * slots * 4 + (3 * W + W * W) * 4 + inv_slots * 4 + 256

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
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _role_split_PRED)),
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
            _role_split_ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 2):
            tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
            fr1 = cute.make_fragment_like(tX_fr1)
            cute.copy(catom, tX_fr1, fr1)
            x1 = fr1.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
                _role_split_ADD, threads_in_group=4)
            sRed[1, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 3):
            tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fr2 = cute.make_fragment_like(tX_fr2)
            cute.copy(catom, tX_fr2, fr2)
            x2 = fr2.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
                _role_split_ADD, threads_in_group=4)
            sRed[2, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 4):
            tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fr3 = cute.make_fragment_like(tX_fr3)
            cute.copy(catom, tX_fr3, fr3)
            x3 = fr3.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0),
                _role_split_ADD, threads_in_group=4)
            sRed[3, warp * 8 + lane // 4] = pval
        tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        cute.copy(catom, tX_frc, frc)
        xc = frc.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _role_split_ADD, threads_in_group=4)
        sRed[S - 1, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- inverses: current redundant, history source i on warp i
        v = Float32(0.0)
        for _q0 in range(warps * _role_split_PRED // 32):
            v = v + sRed[S - 1, lane + _q0 * 32]
        invc = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _role_split_ADD, threads_in_group=32) / _role_split_D
            + _role_split_EPS,
            fastmath=True,
        )
        if cutlass.const_expr(S > 1):
            if warp < S - 1:
                vh = Float32(0.0)
                for _q1 in range(warps * _role_split_PRED // 32):
                    vh = vh + sRed[warp, lane + _q1 * 32]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, _role_split_ADD, threads_in_group=32) / _role_split_D
                    + _role_split_EPS,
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
                _role_split_ADD, threads_in_group=4)
            sRed[nr + w, warp * 8 + lane // 4] = pval
        if tidx < W * W:
            sW2[tidx] = router_w2[tidx].to(Float32)
        cute.arch.barrier()

        # ---- channel w finished by warp w: BF16 -> GELU -> BF16
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                v = Float32(0.0)
                for _q2 in range(warps * _role_split_PRED // 32):
                    v = v + sRed[nr + w, lane + _q2 * 32]
                h1 = cute.arch.warp_reduction(v, _role_split_ADD, threads_in_group=32).to(BFloat16).to(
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
                shared_scores[i] = cute.arch.warp_reduction(hv * wv, _role_split_ADD, threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax for this role
        if warp == 0:
            lmax = shared_scores[0]
            if cutlass.const_expr(S > 1):
                lmax = _max_fp32(lmax, shared_scores[1])
            if cutlass.const_expr(S > 2):
                lmax = _max_fp32(lmax, shared_scores[2])
            if cutlass.const_expr(S > 3):
                lmax = _max_fp32(lmax, shared_scores[3])
            if cutlass.const_expr(S > 4):
                lmax = _max_fp32(lmax, shared_scores[4])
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
            _role_split_ADD, threads_in_group=4)
        sRed[S, warp * 8 + lane // 4] = pval
        cute.arch.barrier()
        v = Float32(0.0)
        for _q3 in range(warps * _role_split_PRED // 32):
            v = v + sRed[S, lane + _q3 * 32]
        io0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _role_split_ADD, threads_in_group=32) / _role_split_D
            + _role_split_EPS,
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
        tl_shape = (1, _role_split_D)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _role_split_D), stride=(_role_split_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _role_split_D), stride=(_role_split_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _role_split_D), stride=(_role_split_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _role_split_D), stride=(_role_split_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _role_split_D), stride=(_role_split_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _role_split_D), stride=(_role_split_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _role_split_D), stride=(_role_split_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _role_split_D), stride=(_role_split_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _role_split_D), stride=(_role_split_D, 1)))
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * R, _role_split_D), stride=(_role_split_D, 1)))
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
        self.x = current.view(-1, _small_row_D)
        self.M = self.x.shape[0]
        if len(history) != self.S - 1:
            raise ValueError('history length does not match source count')
        hist = [h.view(-1, _small_row_D) for h in history]
        self.hs = hist + [self.x] * (4 - len(hist))
        dev = self.x.device
        self.buf = torch.empty((self.M * self.R, _small_row_D), dtype=self.x.dtype, device=dev)
        self.outs = [self.buf[r * self.M:(r + 1) * self.M] for r in range(self.R)]
        self.out4 = self.outs + [self.outs[0]] * (4 - self.R)
        self.gs = weights['source_gain'].contiguous().view(1, _small_row_D)
        self.gp = weights['post_gain'].contiguous().view(self.R, _small_row_D)
        self.grn = weights['router_gain'].contiguous().view(1, _small_row_D)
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


_cute_FUSED_MAX_M = int('512')


_large_row_RT_BM = 16          # rows per CTA


def _large_row_router_active(plan):
    # 冻结默认上限为 512；还须能整分成每块 16 行，外层 CuTe router 才接管。
    return plan.M > _cute_FUSED_MAX_M and plan.M % _large_row_RT_BM == 0


_large_row_RT_THREADS = 512


def _large_row_router_threads(S, R):
    # 512 threads (16 warps) measured best on card 7; 1024 threads (32 warps) is
    # 5-12 us slower per router call because the 1024-thread build needs 8-byte
    # staging copies and 32-warp barriers/reductions (probe/lg5_check6_1024.log).
    return _large_row_RT_THREADS


_large_row_COMPILED = {}


_large_row_D = 4096


_large_row_SD = _large_row_D + 8          # padded shared row stride: 8 BF16 = 4 banks/row, conflict-free


_large_row_ADD = operator.add


_large_row_EPS = 1e-6


def _large_row_make_router(S, R, threads=_large_row_RT_THREADS, dbg=False):
    W = S * R
    NT = (W + 7) // 8
    NPAD = NT * 8
    warps = threads // 32
    KT = 16 * warps          # K columns per k-tile (one k16 atom per warp)
    ktiles = _large_row_D // KT
    vec = 8 if threads <= 512 else 4
    nvec = _large_row_D // (threads * vec)
    sq_split = max(1, warps // _large_row_RT_BM)      # warps that cooperate on one row's sumsq
    sq_cols = _large_row_D // sq_split
    nchunk = sq_cols // (32 * vec)
    smem_bytes = (
        _large_row_RT_BM * _large_row_SD * 2
        + warps * _large_row_RT_BM * NPAD * 4
        + warps * _large_row_RT_BM * 4
        + _large_row_RT_BM * 4
        + NPAD * NPAD * 4
        + 2 * _large_row_RT_BM * NPAD * 4
        + 512
    )

    @cute.kernel
    def kernel(current_tensor: cute.Tensor, router_gain_tensor: cute.Tensor, router_w1: cute.Tensor,
               mBf: cute.Tensor, router_w2: cute.Tensor, static_weight: cute.Tensor, mSc: cute.Tensor,
               mDbgInv: cute.Tensor, mDbgDot: cute.Tensor,
               tiled_mma: cute.TiledMma):
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sX = smem.allocate_tensor(
            BFloat16,
            cute.make_layout((_large_row_RT_BM, _large_row_D), stride=(_large_row_SD, 1)),
            byte_alignment=16,
        )
        sC = smem.allocate_tensor(Float32, cute.make_layout((warps, _large_row_RT_BM, NPAD)),
                                  byte_alignment=4)
        sSq = smem.allocate_tensor(Float32, cute.make_layout((warps,)), byte_alignment=4)
        sInv = smem.allocate_tensor(Float32, cute.make_layout((_large_row_RT_BM,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((NPAD * NPAD,)), byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((_large_row_RT_BM, NPAD)), byte_alignment=4)
        sSC = smem.allocate_tensor(Float32, cute.make_layout((_large_row_RT_BM, NPAD)), byte_alignment=4)

        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=16 * vec)
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _large_row_D)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        thra = tiled_a.get_slice(tidx)
        # one warp owns a whole row for the sumsq pass: 16 chunks of 8 per lane
        view32 = cute.make_layout(((32, 1), (vec, nchunk)),
                                  stride=((vec, 1), (1, vec * 32)))
        tiled32 = cute.make_tiled_copy(catom, view32, (1, sq_cols))
        thr32 = tiled32.get_slice(lane)

        row0 = bid * _large_row_RT_BM

        # ---- stage: `current` rows once, coalesced 128-bit async copies
        for r in cutlass.range_constexpr(_large_row_RT_BM):
            cute.copy(gasync, thra.partition_S(cute.local_tile(current_tensor, tl_shape, (row0 + r, 0))),
                      thra.partition_D(cute.local_tile(sX, tl_shape, (r, 0))))
        cute.arch.cp_async_commit_group()
        for base in cutlass.range_constexpr((NPAD * NPAD + threads - 1) // threads):
            widx = base * threads + tidx
            if widx < NPAD * NPAD:
                sW2[widx] = router_w2[widx].to(Float32)
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        # ---- row sums of squares (warp r owns row r), reference mean+eps+rsqrt
        if warp < _large_row_RT_BM * sq_split:
            row = warp % _large_row_RT_BM
            part = warp // _large_row_RT_BM
            sXr = cute.local_tile(sX, (1, sq_cols), (row, part))
            fr = cute.make_fragment_like(thr32.partition_S(sXr))
            cute.copy(catom, thr32.partition_S(sXr), fr)
            x = fr.load().to(Float32)
            sSq[warp] = cute.arch.warp_reduction(
                (x * x).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0), _large_row_ADD, threads_in_group=32)
        cute.arch.barrier()
        if tidx < _large_row_RT_BM:
            v = Float32(0.0)
            for part in cutlass.range_constexpr(sq_split):
                v = v + sSq[part * _large_row_RT_BM + tidx]
            sInv[tidx] = cute.math.rsqrt(v / _large_row_D + _large_row_EPS, fastmath=True)
            if cutlass.const_expr(dbg):
                mDbgInv[row0 + tidx] = sInv[tidx]
        cute.arch.barrier()

        # ---- normalise in place: bf16(x * inv * gamma), gamma = bf16(router_norm+1)
        tSg = thr.partition_S(cute.local_tile(router_gain_tensor, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom, tSg, frg)
        gv = frg.load().to(Float32)
        for r in cutlass.range_constexpr(_large_row_RT_BM):
            sXr = cute.local_tile(sX, tl_shape, (r, 0))
            tS = thr.partition_S(sXr)
            fr = cute.make_fragment_like(tS)
            cute.copy(catom, tS, fr)
            x = fr.load().to(Float32)
            inv = sInv[r]
            frn = cute.make_fragment_like(fr)
            frn.store((x * inv * gv).to(BFloat16))
            cute.copy(catom, frn, thr.partition_D(sXr))
        cute.arch.barrier()

        # ---- W1 projection: m16n8k16, K split across the 16 warps
        thr_mma = tiled_mma.get_slice(tidx)
        accs = []
        for _n in cutlass.range_constexpr(NT):
            accs.append(tiled_mma.make_fragment_C(tiled_mma.partition_shape_C((16, 8))))
        for n in cutlass.range_constexpr(NT):
            accs[n].fill(Float32(0.0))
        # W1 comes from a prepare()-time fragment-major repack: each lane's 4 mma B
        # values are one contiguous 8 B word, so the load is 1 instruction and 1x
        # sector traffic (the plain layout costs 2 instructions and 2x sectors).
        bfr = []
        bfr1 = []
        for n in cutlass.range_constexpr(NT):
            fr = tiled_mma.make_fragment_B(
                thr_mma.partition_B(cute.local_tile(router_w1, (8, KT), (n, 0))))
            bfr.append(fr)
            bfr1.append(cute.coalesce(fr))
        atom64 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                     num_bits_per_copy=64)
        for k in cutlass.range_constexpr(ktiles):
            tCsA = thr_mma.partition_A(cute.local_tile(sX, (_large_row_RT_BM, KT), (0, k)))
            tCrA = tiled_mma.make_fragment_A(tCsA)
            cute.autovec_copy(tCsA, tCrA)
            for n in cutlass.range_constexpr(NT):
                src = cute.local_tile(
                    mBf, (4,), (((k * warps + warp) * NT + n) * 32 + lane,))
                cute.copy(atom64, src, bfr1[n])
                cute.gemm(tiled_mma, accs[n], tCrA, bfr[n], accs[n])
        i = lane // 4
        j = lane % 4
        for n in cutlass.range_constexpr(NT):
            sC[warp, i, n * 8 + 2 * j] = accs[n][0, 0, 0]
            sC[warp, i, n * 8 + 2 * j + 1] = accs[n][1, 0, 0]
            sC[warp, i + 8, n * 8 + 2 * j] = accs[n][2, 0, 0]
            sC[warp, i + 8, n * 8 + 2 * j + 1] = accs[n][3, 0, 0]
        cute.arch.barrier()

        # ---- reduce the 16 per-warp partials
        if tidx < _large_row_RT_BM * NPAD:
            r = tidx // NPAD
            c = tidx % NPAD
            v = Float32(0.0)
            for w in cutlass.range_constexpr(warps):
                v = v + sC[w, r, c]
            sSC[r, c] = v
            if cutlass.const_expr(dbg):
                mDbgDot[row0 + r, c] = v
        cute.arch.barrier()

        # ---- tail: bf16 -> GELU -> bf16 (warp r owns row r)
        if warp < _large_row_RT_BM:
            if lane < NPAD:
                h1 = sSC[warp, lane].to(BFloat16).to(Float32)
                sH[warp, lane] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476)))\
                    .to(BFloat16).to(Float32)
        cute.arch.barrier()
        # ---- W2 GEMV: score_n = sum_j h_j * w2[n, j], bf16 -> fp32 + static
        if warp < _large_row_RT_BM:
            if lane < W:
                a = Float32(0.0)
                for jj in cutlass.range_constexpr(W):
                    a = a + sH[warp, jj] * sW2[lane * NPAD + jj]
                sSC[warp, lane] = a.to(BFloat16).to(Float32) + static_weight[lane].to(Float32)
        cute.arch.barrier()
        # ---- per-role softmax (lane r owns role r), fp32 exp, S=2 bf16 probs
        if warp < _large_row_RT_BM:
            if lane < R:
                mx = sSC[warp, lane * S]
                for s in cutlass.range_constexpr(1, S):
                    mx = _max_fp32(mx, sSC[warp, lane * S + s])
                p0 = cute.math.exp(sSC[warp, lane * S] - mx)
                tot = p0
                for s in cutlass.range_constexpr(1, S):
                    tot = tot + cute.math.exp(sSC[warp, lane * S + s] - mx)
                for s in cutlass.range_constexpr(S):
                    p = cute.math.exp(sSC[warp, lane * S + s] - mx) / tot
                    if cutlass.const_expr(S == 2):
                        # CuTe 4.5.2: the division result is a bare ArithValue,
                        # so wrap it before the reference BF16 probability round.
                        p = Float32(p).to(BFloat16).to(Float32)
                    mSc[row0 + warp, lane * S + s] = p

    @cute.jit
    def launch(curp: cute.Pointer, grnp: cute.Pointer, w1p: cute.Pointer,
               wfp: cute.Pointer, w2p: cute.Pointer, stp: cute.Pointer, scp: cute.Pointer,
               dip: cute.Pointer, ddp: cute.Pointer, M: Int32, stream):
        atom = cute.nvgpu.warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16))
        tiled_mma = cute.make_tiled_mma(atom, atom_layout_mnk=(1, 1, warps))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _large_row_D), stride=(_large_row_D, 1)))
        router_gain_tensor = cute.make_tensor(grnp, cute.make_layout((1, _large_row_D), stride=(_large_row_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((NPAD, _large_row_D), stride=(_large_row_D, 1)))
        mBf = cute.make_tensor(wfp, cute.make_layout((ktiles * warps * NT * 32 * 4,),
                                                     stride=(1,)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((NPAD * NPAD,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        mSc = cute.make_tensor(scp, cute.make_layout((M, W), stride=(W, 1)))
        mDbgInv = cute.make_tensor(dip, cute.make_layout((M,), stride=(1,)))
        mDbgDot = cute.make_tensor(ddp, cute.make_layout((M, NPAD), stride=(NPAD, 1)))
        kernel(
            current_tensor,
            router_gain_tensor,
            router_w1,
            mBf,
            router_w2,
            static_weight,
            mSc,
            mDbgInv,
            mDbgDot,
            tiled_mma,
        ).launch(grid=[M // _large_row_RT_BM, 1, 1], block=[threads, 1, 1], smem=smem_bytes, stream=stream)

    return launch


def _large_row_get_router(S, R, dbg=False, threads=None):
    threads = threads or _large_row_RT_THREADS
    key = ('rt5', S, R, dbg, threads)
    if key not in _large_row_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _large_row_make_router(S, R, threads=threads, dbg=dbg)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _large_row_COMPILED[key] = cute.compile(launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b,
                                      ptr_f, ptr_f, ptr_f, Int32(1), stream)
    return _large_row_COMPILED[key]


def _large_row_pack_w1(w1p, W, NPAD, threads=None):
    """Fragment-major W1 repack: w1f[(idx*32+lane)*4+v] holds the 4 mma B values
    (k, k+1, k+8, k+9) that lane `lane` consumes for (k-tile j, warp w, n-tile n)."""
    threads = threads or _large_row_RT_THREADS
    warps = threads // 32
    KT = 16 * warps
    ktiles = _large_row_D // KT
    NT = NPAD // 8
    dev = w1p.device
    lane = torch.arange(32, device=dev)
    nrow = (lane // 4) % 8
    k0 = 2 * (lane % 4)
    jj = torch.arange(ktiles, device=dev)
    ww = torch.arange(warps, device=dev)
    nn = torch.arange(NT, device=dev)
    _vv = torch.arange(4, device=dev)
    # (ktiles, warps, NT, 32, 4)
    rows = (nn[None, None, :, None, None] * 8 + nrow[None, None, None, :, None]).expand(
        ktiles, warps, NT, 32, 4)
    cols = (jj[:, None, None, None, None] * KT + ww[None, :, None, None, None] * 16
            + k0[None, None, None, :, None]
            + torch.tensor([0, 1, 8, 9], device=dev)[None, None, None, None, :]
            ).expand(ktiles, warps, NT, 32, 4)
    return w1p[rows, cols].reshape(-1).contiguous()


def prepare_prefill_layout(w1, w2, sources, roles):
    width = sources * roles
    padded = (width + 7) // 8 * 8
    projection = torch.nn.functional.pad(w1, (0, 0, 0, padded - width))
    fragments = _large_row_pack_w1(projection, width, padded, _large_row_router_threads(sources, roles))
    second = torch.nn.functional.pad(w2, (0, padded - width, 0, padded - width))
    return projection, fragments, second


class LargeRowPlan:
    """State-G plan with the M=4096 router re-pointed to the CuTe DSL
    kernel."""

    def __init__(self, inner, layout):
        self.inner = inner
        self.router = None
        if _large_row_router_active(inner):
            W = inner.S * inner.R
            NPAD = ((W + 7) // 8) * 8
            _dev = inner.x.device
            self.NPAD = NPAD
            th = _large_row_router_threads(inner.S, inner.R)
            self.router = _large_row_get_router(inner.S, inner.R, threads=th)
            self.w1p, self.w1f, self.w2p = layout
            self.st = inner.st.view(-1).contiguous()
            self.grn1 = inner.grn.contiguous()

    def _p(self, t, dt):
        return self.inner._p(t, dt)

    def __call__(self):
        inner = self.inner
        if self.router is None:
            # 外层 router 未接管就执行 inner 已选实现；官方 M256 和历史 M512/S3/R4 使用融合核。
            return inner()
        from cuda.bindings.driver import CUstream
        stream = torch.cuda.current_stream().cuda_stream
        bf, f32 = BFloat16, Float32
        junk = self._p(inner.probs, f32)
        # 官方 M1024/M4096：先写 [M,R×S] 概率表，再把表连同原始来源交给 mix。
        # 按 16 行组织路由投影，把小得多的概率表交给下一核；mix 阶段再读来源向量，
        # 两个 kernel 之间无需传递每路的 4096 维混合中间值。
        self.router(self._p(inner.x, bf), self._p(self.grn1, bf), self._p(self.w1p, bf),
                    self._p(self.w1f, bf), self._p(self.w2p, bf), self._p(self.st, bf),
                    self._p(inner.probs, f32), junk, junk, Int32(inner.M), CUstream(stream))
        # 概率是两次发射之间传递的中间结果。混合核仍读取原始 history 与 current，完成归一化、混合和残差写回。
        args = (self._p(inner.hs[0], bf), self._p(inner.hs[1], bf),
                self._p(inner.hs[2], bf), self._p(inner.hs[3], bf),
                self._p(inner.x, bf), self._p(inner.probs, f32),
                self._p(inner.gs, bf), self._p(inner.gp, bf),
                self._p(inner.out4[0], bf), self._p(inner.out4[1], bf),
                self._p(inner.out4[2], bf), self._p(inner.out4[3], bf))
        if inner.mix_kind == 'pipe':
            inner.mix(*args, Int32(inner.M), Int32(inner.pipe_ctas), CUstream(stream))
        else:
            inner.mix(*args, Int32(inner.M), CUstream(stream))
        return tuple(o.view_as(inner._current) for o in inner.out4)


def _cute_mix_kind(S, R):
    """Measured M=4096 choice (probe/int_batch1.log,
    notes/iter2-integrator.md):

    the persistent double-buffered mix wins only at S=5 / R=4 and the register-lean mix only for the single-role finals;
    every other case keeps the parent mix.
    """
    if R == 1:
        return 'lean'
    if S == 5:
        return 'pipe'
    return 'base'


_cute_COMPILED = {}


def _cute_make_mix_pipe(S, R, threads=512, stream=False, row_stride=None):
    ST_MODE = (cute.nvgpu.StoreCacheMode.STREAMING if stream
               else cute.nvgpu.StoreCacheMode.WRITE_BACK)
    LD_MODE = (cute.nvgpu.LoadCacheMode.STREAMING if stream
               else cute.nvgpu.LoadCacheMode.ALWAYS)
    # .cs (STREAMING) already implies an evict-first policy; PTX rejects
    # combining it with an explicit L1::evict_first modifier.
    LD_EVICT = cute.nvgpu.CacheEvictionPriority.EVICT_NORMAL
    """Persistent, double-buffered version of `self_mudd_cute._make_mix`.

    Same arithmetic and rounding as the shipped kernel; only the scheduling
    changes: each CTA walks rows with a grid stride and issues the next row's
    cp.async source copies before computing the current row.
    """
    vec = 8
    nvec = _cute_D // (threads * vec)
    warps = threads // 32
    slots = S + R
    smem_bytes = 2 * S * _cute_D * 2 + warps * slots * 4

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mSc: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_0: cute.Tensor, output_1: cute.Tensor, output_2: cute.Tensor, output_3: cute.Tensor,
               view: cute.Layout, tl_shape: cute.Shape, M: Int32):
        tidx, _, _ = cute.arch.thread_idx()
        pid, _, _ = cute.arch.block_idx()
        gx, _, _ = cute.arch.grid_dim()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((warps, slots)), byte_alignment=4)
        sX = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((2 * S, _cute_D), order=(1, 0)),
                                  byte_alignment=16)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=128)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        thra = tiled_a.get_slice(tidx)
        catom_g = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), BFloat16, num_bits_per_copy=128,
                                      load_cache_mode=LD_MODE, l1c_evict_priority=LD_EVICT)
        catom_s = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), BFloat16, num_bits_per_copy=128,
                                      store_cache_mode=ST_MODE)
        tiled_g = cute.make_tiled_copy(catom_g, view, tl_shape)
        thrg = tiled_g.get_slice(tidx)
        tiled_s = cute.make_tiled_copy(catom_s, view, tl_shape)
        thrs = tiled_s.get_slice(tidx)
        srcs = [history_0, history_1, history_2, history_3][:S - 1] + [current_tensor]

        # ---- prologue: stage row `pid` into buffer 0
        for i in cutlass.range_constexpr(S):
            cute.copy(gasync, thra.partition_S(cute.local_tile(srcs[i], tl_shape, (pid, 0))),
                      thra.partition_D(cute.local_tile(sX, tl_shape, (i, 0))))
        cute.arch.cp_async_commit_group()

        nitems = (M - pid + gx - 1) // gx
        for idx in cutlass.range(0, nitems, 1):
            row = pid + idx * gx
            buf = idx % 2
            nbuf = (idx + 1) % 2
            # prefetch the next row (clamped on the last iteration) into nbuf
            nrow = _min_i32(row + gx, M - 1)
            for i in cutlass.range_constexpr(S):
                cute.copy(gasync, thra.partition_S(cute.local_tile(srcs[i], tl_shape, (nrow, 0))),
                          thra.partition_D(cute.local_tile(sX, tl_shape, (nbuf * S + i, 0))))
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.barrier()

            # ---- row sums of squares for every source (buffer buf)
            xf = []
            for i in cutlass.range_constexpr(S):
                tile = cute.local_tile(sX, tl_shape, (buf * S + i, 0))
                fr = cute.make_fragment_like(thr.partition_S(tile))
                cute.copy(catom, thr.partition_S(tile), fr)
                x = fr.load().to(Float32)
                xf.append(x)
                sRed[warp, i] = cute.arch.warp_reduction(
                    (x * x).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _cute_ADD, threads_in_group=32)
            cute.arch.barrier()
            inv = []
            for i in cutlass.range_constexpr(S):
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, i]
                inv.append(cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                    fastmath=True))

            # ---- mix
            m = []
            for r in cutlass.range_constexpr(R):
                acc = xf[0] * (mSc[row, r * S].to(Float32) * inv[0])
                for i in cutlass.range_constexpr(1, S):
                    acc = acc + xf[i] * (mSc[row, r * S + i].to(Float32) * inv[i])
                m.append(acc)
            gs = thrg.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
            frg = cute.make_fragment_like(gs)
            cute.copy(catom_g, gs, frg)
            gsv = frg.load().to(Float32)
            mm = []
            for r in cutlass.range_constexpr(R):
                mv = m[r] * gsv
                mm.append(mv)
                sRed[warp, S + r] = cute.arch.warp_reduction(
                    (mv * mv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                     reduction_profile=0), _cute_ADD, threads_in_group=32)
            cute.arch.barrier()
            io = []
            for r in cutlass.range_constexpr(R):
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, S + r]
                io.append(cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                    fastmath=True))
            outs = [output_0, output_1, output_2, output_3][:R]
            xc = xf[S - 1]
            for r in cutlass.range_constexpr(R):
                mv = mm[r]
                if S == 4:
                    mv = mv.to(BFloat16).to(Float32)
                tO = thrs.partition_D(cute.local_tile(outs[r], tl_shape, (row, 0)))
                frO = cute.make_fragment_like(tO)
                gp = cute.make_fragment_like(frg)
                cute.copy(catom_g, thrg.partition_S(cute.local_tile(post_gain, tl_shape, (r, 0))), gp)
                frO.store((xc + (mv * io[r]) * gp.load().to(Float32)).to(BFloat16))
                cute.copy(catom_s, frO, tO)
            # all threads must be done reading buffer `buf` before it is
            # refilled two iterations from now
            cute.arch.barrier()

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, scp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               o0p: cute.Pointer, o1p: cute.Pointer, o2p: cute.Pointer, o3p: cute.Pointer,
               M: Int32, nctas: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _cute_D)
        W = S * R
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        mSc = cute.make_tensor(scp, cute.make_layout((M, W), stride=(W, 1)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _cute_D), stride=(_cute_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _cute_D), stride=(_cute_D, 1)))
        rs = _cute_D if row_stride is None else row_stride
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _cute_D), stride=(rs, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _cute_D), stride=(rs, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _cute_D), stride=(rs, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _cute_D), stride=(rs, 1)))
        kernel(
            history_0,
            history_1,
            history_2,
            history_3,
            current_tensor,
            mSc,
            source_gain,
            post_gain,
            output_0,
            output_1,
            output_2,
            output_3,
            view,
            tl_shape,
            M,
        ).launch(grid=[nctas, 1, 1], block=[threads, 1, 1], smem=smem_bytes, stream=stream)

    return launch


_cute_PIPE_CTAS = 0


def _cute_get_mix_pipe(S, R, threads):
    key = ('pipe', S, R, threads)
    if key not in _cute_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _cute_make_mix_pipe(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _cute_COMPILED[key] = cute.compile(
            launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f, ptr_b, ptr_b,
            ptr_b, ptr_b, ptr_b, ptr_b, Int32(1), Int32(_cute_PIPE_CTAS), stream)
    return _cute_COMPILED[key]


_cute_MIX_THREADS = 512


def _cute_pipe_ctas():
    """Persistent grid size: one CTA per SM (SELF_MUDD_PIPE_CTAS override kept for tests)."""
    if _cute_PIPE_CTAS:
        return _cute_PIPE_CTAS
    return torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count


def _cute_make_mix_lean(S, R, threads=512, stream=False, row_stride=None):
    ST_MODE = (cute.nvgpu.StoreCacheMode.STREAMING if stream
               else cute.nvgpu.StoreCacheMode.WRITE_BACK)
    LD_MODE = (cute.nvgpu.LoadCacheMode.STREAMING if stream
               else cute.nvgpu.LoadCacheMode.ALWAYS)
    # .cs (STREAMING) already implies an evict-first policy; PTX rejects
    # combining it with an explicit L1::evict_first modifier.
    LD_EVICT = cute.nvgpu.CacheEvictionPriority.EVICT_NORMAL
    """Two-phase version of the shipped mix: sources stay in shared memory.

    The shipped kernel keeps every source fragment (`x0..x3`), every mixed
    accumulator (`m0..m3`) and every output-scale vector (`mm0..mm3`) live at
    the same time (82 registers at S=4, 88 at S=5, so only one CTA fits per SM
    at 512 threads).  Here the sumsq pass discards each source fragment, the mix
    pass reloads it from shared, and `mm = m * source_gain` is recomputed at the
    writeback instead of being kept.  Live FP32 values per thread drop from
    (S + 2R) * 8 to about (R + 3) * 8.

    Arithmetic and rounding order are identical to the shipped kernel.
    """
    vec = 8
    nvec = _cute_D // (threads * vec)
    warps = threads // 32
    slots = S + R
    smem_bytes = S * _cute_D * 2 + warps * slots * 4

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mSc: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_0: cute.Tensor, output_1: cute.Tensor, output_2: cute.Tensor, output_3: cute.Tensor,
               view: cute.Layout, tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((warps, slots)), byte_alignment=4)
        sX = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((S, _cute_D), order=(1, 0)),
                                  byte_alignment=16)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=128)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        thra = tiled_a.get_slice(tidx)
        catom_g = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), BFloat16, num_bits_per_copy=128,
                                      load_cache_mode=LD_MODE, l1c_evict_priority=LD_EVICT)
        catom_s = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), BFloat16, num_bits_per_copy=128,
                                      store_cache_mode=ST_MODE)
        tiled_g = cute.make_tiled_copy(catom_g, view, tl_shape)
        thrg = tiled_g.get_slice(tidx)
        tiled_s = cute.make_tiled_copy(catom_s, view, tl_shape)
        thrs = tiled_s.get_slice(tidx)
        srcs = [history_0, history_1, history_2, history_3][:S - 1] + [current_tensor]

        for i in cutlass.range_constexpr(S):
            cute.copy(gasync, thra.partition_S(cute.local_tile(srcs[i], tl_shape, (row, 0))),
                      thra.partition_D(cute.local_tile(sX, tl_shape, (i, 0))))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        # ---- phase B: row sums of squares; every source fragment dies here
        for i in cutlass.range_constexpr(S):
            tile = cute.local_tile(sX, tl_shape, (i, 0))
            fr = cute.make_fragment_like(thr.partition_S(tile))
            cute.copy(catom, thr.partition_S(tile), fr)
            x = fr.load().to(Float32)
            sRed[warp, i] = cute.arch.warp_reduction(
                (x * x).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0), _cute_ADD, threads_in_group=32)
        cute.arch.barrier()
        inv = []
        for i in cutlass.range_constexpr(S):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, i]
            inv.append(cute.math.rsqrt(
                cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                fastmath=True))

        # ---- phase D: mix; reload each source from shared once, R accumulators live
        m = []
        for r in cutlass.range_constexpr(R):
            m.append(Float32(0.0))
        for i in cutlass.range_constexpr(S):
            tile = cute.local_tile(sX, tl_shape, (i, 0))
            fr = cute.make_fragment_like(thr.partition_S(tile))
            cute.copy(catom, thr.partition_S(tile), fr)
            x = fr.load().to(Float32)
            for r in cutlass.range_constexpr(R):
                m[r] = m[r] + x * (mSc[row, r * S + i].to(Float32) * inv[i])

        # ---- phase E: output norms from the FP32 mixed value
        tSg = thrg.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom_g, tSg, frg)
        gs = frg.load().to(Float32)
        for r in cutlass.range_constexpr(R):
            mv = m[r] * gs
            sRed[warp, S + r] = cute.arch.warp_reduction(
                (mv * mv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0), _cute_ADD, threads_in_group=32)
        cute.arch.barrier()
        io = []
        for r in cutlass.range_constexpr(R):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + r]
            io.append(cute.math.rsqrt(
                cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                fastmath=True))

        # ---- phase F: writeback; current is reloaded from shared, mm recomputed
        tSx = cute.local_tile(sX, tl_shape, (S - 1, 0))
        frc = cute.make_fragment_like(thr.partition_S(tSx))
        cute.copy(catom, thr.partition_S(tSx), frc)
        xc = frc.load().to(Float32)
        outs = [output_0, output_1, output_2, output_3][:R]
        for r in cutlass.range_constexpr(R):
            mv = m[r] * gs
            if S == 4:
                mv = mv.to(BFloat16).to(Float32)
            tO = thrs.partition_D(cute.local_tile(outs[r], tl_shape, (row, 0)))
            frO = cute.make_fragment_like(tO)
            gp = cute.make_fragment_like(frg)
            cute.copy(catom_g, thrg.partition_S(cute.local_tile(post_gain, tl_shape, (r, 0))), gp)
            frO.store((xc + (mv * io[r]) * gp.load().to(Float32)).to(BFloat16))
            cute.copy(catom_s, frO, tO)

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, scp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               o0p: cute.Pointer, o1p: cute.Pointer, o2p: cute.Pointer, o3p: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _cute_D)
        W = S * R
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        mSc = cute.make_tensor(scp, cute.make_layout((M, W), stride=(W, 1)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _cute_D), stride=(_cute_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _cute_D), stride=(_cute_D, 1)))
        rs = _cute_D if row_stride is None else row_stride
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _cute_D), stride=(rs, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _cute_D), stride=(rs, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _cute_D), stride=(rs, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _cute_D), stride=(rs, 1)))
        kernel(
            history_0,
            history_1,
            history_2,
            history_3,
            current_tensor,
            mSc,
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


def _cute_get_mix_lean(S, R, threads):
    key = ('lean', S, R, threads)
    if key not in _cute_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _cute_make_mix_lean(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _cute_COMPILED[key] = cute.compile(
            launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f, ptr_b, ptr_b,
            ptr_b, ptr_b, ptr_b, ptr_b, Int32(1), stream)
    return _cute_COMPILED[key]


def _cute_make_mix(S, R, threads=512):
    vec = 8
    nvec = _cute_D // (threads * vec)
    warps = threads // 32
    slots = S + R
    smem_bytes = S * _cute_D * 2 + warps * slots * 4

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mSc: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_0: cute.Tensor, output_1: cute.Tensor, output_2: cute.Tensor, output_3: cute.Tensor,
               view: cute.Layout, tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((warps, slots)), byte_alignment=4)
        sX0 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _cute_D), order=(1, 0)),
                                   byte_alignment=16)
        sXc = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _cute_D), order=(1, 0)),
                                   byte_alignment=16)
        if cutlass.const_expr(S > 2):
            sX1 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _cute_D), order=(1, 0)),
                                       byte_alignment=16)
        if cutlass.const_expr(S > 3):
            sX2 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _cute_D), order=(1, 0)),
                                       byte_alignment=16)
        if cutlass.const_expr(S > 4):
            sX3 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _cute_D), order=(1, 0)),
                                       byte_alignment=16)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=128)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        thra = tiled_a.get_slice(tidx)

        # ---- stage A: stage every source row in shared with async copies, then row sumsq
        cute.copy(gasync, thra.partition_S(cute.local_tile(history_0, tl_shape, (row, 0))),
                  thra.partition_D(sX0))
        if cutlass.const_expr(S > 2):
            cute.copy(gasync, thra.partition_S(cute.local_tile(history_1, tl_shape, (row, 0))),
                      thra.partition_D(sX1))
        if cutlass.const_expr(S > 3):
            cute.copy(gasync, thra.partition_S(cute.local_tile(history_2, tl_shape, (row, 0))),
                      thra.partition_D(sX2))
        if cutlass.const_expr(S > 4):
            cute.copy(gasync, thra.partition_S(cute.local_tile(history_3, tl_shape, (row, 0))),
                      thra.partition_D(sX3))
        cute.copy(gasync, thra.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0))),
                  thra.partition_D(sXc))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        fr0 = cute.make_fragment_like(thr.partition_S(sX0))
        cute.copy(catom, thr.partition_S(sX0), fr0)
        x0 = fr0.load().to(Float32)
        sRed[warp, 0] = cute.arch.warp_reduction(
            (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _cute_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 2):
            fr1 = cute.make_fragment_like(thr.partition_S(sX1))
            cute.copy(catom, thr.partition_S(sX1), fr1)
            x1 = fr1.load().to(Float32)
            sRed[warp, 1] = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _cute_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 3):
            fr2 = cute.make_fragment_like(thr.partition_S(sX2))
            cute.copy(catom, thr.partition_S(sX2), fr2)
            x2 = fr2.load().to(Float32)
            sRed[warp, 2] = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _cute_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 4):
            fr3 = cute.make_fragment_like(thr.partition_S(sX3))
            cute.copy(catom, thr.partition_S(sX3), fr3)
            x3 = fr3.load().to(Float32)
            sRed[warp, 3] = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _cute_ADD, threads_in_group=32)
        frc = cute.make_fragment_like(thr.partition_S(sXc))
        cute.copy(catom, thr.partition_S(sXc), frc)
        xc = frc.load().to(Float32)
        sRed[warp, S - 1] = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _cute_ADD, threads_in_group=32)
        cute.arch.barrier()
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, 0]
        inv0 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                               fastmath=True)
        inv1 = Float32(0.0)
        inv2 = Float32(0.0)
        inv3 = Float32(0.0)
        if cutlass.const_expr(S > 2):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 1]
            inv1 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                                   fastmath=True)
        if cutlass.const_expr(S > 3):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 2]
            inv2 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                                   fastmath=True)
        if cutlass.const_expr(S > 4):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 3]
            inv3 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                                   fastmath=True)
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S - 1]
        invc = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                               fastmath=True)

        # ---- stage B: mixed accumulators straight from shared
        m0 = x0 * (mSc[row, 0].to(Float32) * inv0)
        m1 = Float32(0.0)
        m2 = Float32(0.0)
        m3 = Float32(0.0)
        if cutlass.const_expr(R > 1):
            m1 = x0 * (mSc[row, S].to(Float32) * inv0)
            m2 = x0 * (mSc[row, 2 * S].to(Float32) * inv0)
            m3 = x0 * (mSc[row, 3 * S].to(Float32) * inv0)
        if cutlass.const_expr(S > 2):
            m0 = m0 + x1 * (mSc[row, 1].to(Float32) * inv1)
            if cutlass.const_expr(R > 1):
                m1 = m1 + x1 * (mSc[row, S + 1].to(Float32) * inv1)
                m2 = m2 + x1 * (mSc[row, 2 * S + 1].to(Float32) * inv1)
                m3 = m3 + x1 * (mSc[row, 3 * S + 1].to(Float32) * inv1)
        if cutlass.const_expr(S > 3):
            m0 = m0 + x2 * (mSc[row, 2].to(Float32) * inv2)
            if cutlass.const_expr(R > 1):
                m1 = m1 + x2 * (mSc[row, S + 2].to(Float32) * inv2)
                m2 = m2 + x2 * (mSc[row, 2 * S + 2].to(Float32) * inv2)
                m3 = m3 + x2 * (mSc[row, 3 * S + 2].to(Float32) * inv2)
        if cutlass.const_expr(S > 4):
            m0 = m0 + x3 * (mSc[row, 3].to(Float32) * inv3)
            if cutlass.const_expr(R > 1):
                m1 = m1 + x3 * (mSc[row, S + 3].to(Float32) * inv3)
                m2 = m2 + x3 * (mSc[row, 2 * S + 3].to(Float32) * inv3)
                m3 = m3 + x3 * (mSc[row, 3 * S + 3].to(Float32) * inv3)
        m0 = m0 + xc * (mSc[row, S - 1].to(Float32) * invc)
        if cutlass.const_expr(R > 1):
            m1 = m1 + xc * (mSc[row, 2 * S - 1].to(Float32) * invc)
            m2 = m2 + xc * (mSc[row, 3 * S - 1].to(Float32) * invc)
            m3 = m3 + xc * (mSc[row, 4 * S - 1].to(Float32) * invc)

        tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom, tSg, frg)
        gs = frg.load().to(Float32)
        mm0 = m0 * gs
        sRed[warp, S] = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _cute_ADD, threads_in_group=32)
        if cutlass.const_expr(R > 1):
            mm1 = m1 * gs
            mm2 = m2 * gs
            mm3 = m3 * gs
            sRed[warp, S + 1] = cute.arch.warp_reduction(
                (mm1 * mm1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _cute_ADD, threads_in_group=32)
            sRed[warp, S + 2] = cute.arch.warp_reduction(
                (mm2 * mm2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _cute_ADD, threads_in_group=32)
            sRed[warp, S + 3] = cute.arch.warp_reduction(
                (mm3 * mm3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _cute_ADD, threads_in_group=32)
        cute.arch.barrier()
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S]
        io0 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                              fastmath=True)
        if cutlass.const_expr(R > 1):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + 1]
            io1 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                                  fastmath=True)
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + 2]
            io2 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                                  fastmath=True)
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + 3]
            io3 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                                  fastmath=True)
        if cutlass.const_expr(S == 4):
            mm0 = mm0.to(BFloat16).to(Float32)
            if cutlass.const_expr(R > 1):
                mm1 = mm1.to(BFloat16).to(Float32)
                mm2 = mm2.to(BFloat16).to(Float32)
                mm3 = mm3.to(BFloat16).to(Float32)

        # ---- stage C: current + (mixed * inv_out) * post gain
        tO0 = thr.partition_D(cute.local_tile(output_0, tl_shape, (row, 0)))
        frO0 = cute.make_fragment_like(tO0)
        gp0 = cute.make_fragment_like(tSg)
        cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (0, 0))), gp0)
        frO0.store((xc + (mm0 * io0) * gp0.load().to(Float32)).to(BFloat16))
        cute.copy(catom, frO0, tO0)
        if cutlass.const_expr(R > 1):
            tO1 = thr.partition_D(cute.local_tile(output_1, tl_shape, (row, 0)))
            frO1 = cute.make_fragment_like(tO1)
            gp1 = cute.make_fragment_like(tSg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (1, 0))), gp1)
            frO1.store((xc + (mm1 * io1) * gp1.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO1, tO1)
            tO2 = thr.partition_D(cute.local_tile(output_2, tl_shape, (row, 0)))
            frO2 = cute.make_fragment_like(tO2)
            gp2 = cute.make_fragment_like(tSg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (2, 0))), gp2)
            frO2.store((xc + (mm2 * io2) * gp2.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO2, tO2)
            tO3 = thr.partition_D(cute.local_tile(output_3, tl_shape, (row, 0)))
            frO3 = cute.make_fragment_like(tO3)
            gp3 = cute.make_fragment_like(tSg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (3, 0))), gp3)
            frO3.store((xc + (mm3 * io3) * gp3.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO3, tO3)

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, scp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               o0p: cute.Pointer, o1p: cute.Pointer, o2p: cute.Pointer, o3p: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _cute_D)
        W = S * R
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        mSc = cute.make_tensor(scp, cute.make_layout((M, W), stride=(W, 1)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _cute_D), stride=(_cute_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _cute_D), stride=(_cute_D, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        kernel(
            history_0,
            history_1,
            history_2,
            history_3,
            current_tensor,
            mSc,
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


def _cute_get_mix(S, R, threads):
    key = ('mix', S, R, threads)
    if key not in _cute_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _cute_make_mix(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _cute_COMPILED[key] = cute.compile(
            launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f, ptr_b, ptr_b,
            ptr_b, ptr_b, ptr_b, ptr_b, Int32(1), stream)
    return _cute_COMPILED[key]


_cute_OCC_FUSED = {(3, 1): 256, (5, 1): 256}


def _cute_make_fused_lean(S, R, threads=512):
    """Three-loop router fused kernel with the same two-phase live-value
    cut."""
    vec = 8
    nvec = _cute_D // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + R
    slots = nr + W
    smem_bytes = S * _cute_D * 2 + warps * slots * 4 + (3 * W + W * W) * 4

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
        sX = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((S, _cute_D), order=(1, 0)),
                                  byte_alignment=16)
        sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_probs = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=128)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        thra = tiled_a.get_slice(tidx)
        srcs = [history_0, history_1, history_2, history_3][:S - 1] + [current_tensor]

        for i in cutlass.range_constexpr(S):
            cute.copy(gasync, thra.partition_S(cute.local_tile(srcs[i], tl_shape, (row, 0))),
                      thra.partition_D(cute.local_tile(sX, tl_shape, (i, 0))))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        # ---- phase B: row sums of squares; every source fragment dies here
        for i in cutlass.range_constexpr(S):
            tile = cute.local_tile(sX, tl_shape, (i, 0))
            fr = cute.make_fragment_like(thr.partition_S(tile))
            cute.copy(catom, thr.partition_S(tile), fr)
            x = fr.load().to(Float32)
            sRed[warp, i] = cute.arch.warp_reduction(
                (x * x).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0), _cute_ADD, threads_in_group=32)
        cute.arch.barrier()
        inv = []
        for i in cutlass.range_constexpr(S):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, i]
            inv.append(cute.math.rsqrt(
                cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                fastmath=True))

        # ---- router: BF16(x*inv*gamma) then column-parallel W1 dots (parent schedule)
        tSgr = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
        frgr = cute.make_fragment_like(tSgr)
        cute.copy(catom, tSgr, frgr)
        txc0 = cute.local_tile(sX, tl_shape, (S - 1, 0))
        frc0 = cute.make_fragment_like(thr.partition_S(txc0))
        cute.copy(catom, thr.partition_S(txc0), frc0)
        nf = (frc0.load().to(Float32) * inv[S - 1] * frgr.load().to(Float32)).to(
            BFloat16).to(Float32)
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom, tSw, frw)
            sRed[warp, nr + w] = cute.arch.warp_reduction(
                (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                     init_val=Float32(0.0),
                                                     reduction_profile=0),
                _cute_ADD, threads_in_group=32)
        if tidx < W * W:
            sW2[tidx] = router_w2[tidx].to(Float32)
        cute.arch.barrier()
        for w in cutlass.range_constexpr(W):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, nr + w]
            h1 = cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32).to(BFloat16).to(Float32)
            sH[w] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                BFloat16).to(Float32)
        cute.arch.barrier()

        hv = Float32(0.0)
        if lane < W:
            hv = sH[lane]
        for w in cutlass.range_constexpr(W):
            wv = Float32(0.0)
            if lane < W:
                wv = sW2[w * W + lane]
            shared_scores[w] = cute.arch.warp_reduction(hv * wv, _cute_ADD,
                                                 threads_in_group=32).to(BFloat16).to(Float32)\
                + static_weight[w].to(Float32)
        cute.arch.barrier()

        for r in cutlass.range_constexpr(R):
            lmax = shared_scores[r * S]
            if cutlass.const_expr(S > 1):
                lmax = _max_fp32(lmax, shared_scores[r * S + 1])
            if cutlass.const_expr(S > 2):
                lmax = _max_fp32(lmax, shared_scores[r * S + 2])
            if cutlass.const_expr(S > 3):
                lmax = _max_fp32(lmax, shared_scores[r * S + 3])
            if cutlass.const_expr(S > 4):
                lmax = _max_fp32(lmax, shared_scores[r * S + 4])
            p0 = cute.math.exp(shared_scores[r * S] - lmax)
            p1 = Float32(0.0)
            p2 = Float32(0.0)
            p3 = Float32(0.0)
            p4 = Float32(0.0)
            if cutlass.const_expr(S > 1):
                p1 = cute.math.exp(shared_scores[r * S + 1] - lmax)
            if cutlass.const_expr(S > 2):
                p2 = cute.math.exp(shared_scores[r * S + 2] - lmax)
            if cutlass.const_expr(S > 3):
                p3 = cute.math.exp(shared_scores[r * S + 3] - lmax)
            if cutlass.const_expr(S > 4):
                p4 = cute.math.exp(shared_scores[r * S + 4] - lmax)
            tot = p0
            if cutlass.const_expr(S > 1):
                tot = tot + p1
            if cutlass.const_expr(S > 2):
                tot = tot + p2
            if cutlass.const_expr(S > 3):
                tot = tot + p3
            if cutlass.const_expr(S > 4):
                tot = tot + p4
            shared_probs[r * S] = p0 / tot
            if cutlass.const_expr(S > 1):
                shared_probs[r * S + 1] = p1 / tot
            if cutlass.const_expr(S > 2):
                shared_probs[r * S + 2] = p2 / tot
            if cutlass.const_expr(S > 3):
                shared_probs[r * S + 3] = p3 / tot
            if cutlass.const_expr(S > 4):
                shared_probs[r * S + 4] = p4 / tot
        cute.arch.barrier()
        if cutlass.const_expr(S == 2):
            for kk in cutlass.range_constexpr(W):
                shared_probs[kk] = shared_probs[kk].to(BFloat16).to(Float32)
            cute.arch.barrier()

        # ---- mix: reload each source from shared once, R accumulators live
        m = []
        for r in cutlass.range_constexpr(R):
            m.append(Float32(0.0))
        for i in cutlass.range_constexpr(S):
            tile = cute.local_tile(sX, tl_shape, (i, 0))
            fr = cute.make_fragment_like(thr.partition_S(tile))
            cute.copy(catom, thr.partition_S(tile), fr)
            x = fr.load().to(Float32)
            for r in cutlass.range_constexpr(R):
                m[r] = m[r] + x * (shared_probs[r * S + i] * inv[i])

        tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom, tSg, frg)
        gs = frg.load().to(Float32)
        mm = []
        for r in cutlass.range_constexpr(R):
            mv = m[r] * gs
            mm.append(mv)
            sRed[warp, S + r] = cute.arch.warp_reduction(
                (mv * mv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0), _cute_ADD, threads_in_group=32)
        cute.arch.barrier()
        io = []
        for r in cutlass.range_constexpr(R):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + r]
            io.append(cute.math.rsqrt(
                cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                fastmath=True))
        if cutlass.const_expr(S == 4):
            for r in cutlass.range_constexpr(R):
                mm[r] = mm[r].to(BFloat16).to(Float32)

        txc = cute.local_tile(sX, tl_shape, (S - 1, 0))
        frc = cute.make_fragment_like(thr.partition_S(txc))
        cute.copy(catom, thr.partition_S(txc), frc)
        xc = frc.load().to(Float32)
        outs = [output_0, output_1, output_2, output_3][:R]
        for r in cutlass.range_constexpr(R):
            tO = thr.partition_D(cute.local_tile(outs[r], tl_shape, (row, 0)))
            frO = cute.make_fragment_like(tO)
            gp = cute.make_fragment_like(frg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (r, 0))), gp)
            frO.store((xc + (mm[r] * io[r]) * gp.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO, tO)

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer, w2p: cute.Pointer,
               stp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               o0p: cute.Pointer, o1p: cute.Pointer, o2p: cute.Pointer, o3p: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _cute_D)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _cute_D), stride=(_cute_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _cute_D), stride=(_cute_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _cute_D), stride=(_cute_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _cute_D), stride=(_cute_D, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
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


def _cute_get_fused_lean(S, R, threads):
    key = ('fusedlean', S, R, threads)
    if key not in _cute_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _cute_make_fused_lean(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _cute_COMPILED[key] = cute.compile(launch, *([ptr_b] * 15), Int32(1), stream)
    return _cute_COMPILED[key]


def _cute_make_fused(S, R, threads=512):
    """One kernel per row: router (norm -> W1 -> GELU -> W2 -> softmax) + mix + writeback.

    Built for small M where a separate router kernel would be a single-CTA dependent MMA
    chain.  The W1 projection is column-parallel across the whole block instead.
    """
    vec = 8
    nvec = _cute_D // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + R
    slots = nr + W
    smem_bytes = S * _cute_D * 2 + warps * slots * 4 + (3 * W + W * W) * 4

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
        sX0 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _cute_D), order=(1, 0)),
                                   byte_alignment=16)
        sXc = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _cute_D), order=(1, 0)),
                                   byte_alignment=16)
        if cutlass.const_expr(S > 2):
            sX1 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _cute_D), order=(1, 0)),
                                       byte_alignment=16)
        if cutlass.const_expr(S > 3):
            sX2 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _cute_D), order=(1, 0)),
                                       byte_alignment=16)
        if cutlass.const_expr(S > 4):
            sX3 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _cute_D), order=(1, 0)),
                                       byte_alignment=16)
        sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_probs = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=128)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        thra = tiled_a.get_slice(tidx)

        cute.copy(gasync, thra.partition_S(cute.local_tile(history_0, tl_shape, (row, 0))),
                  thra.partition_D(sX0))
        if cutlass.const_expr(S > 2):
            cute.copy(gasync, thra.partition_S(cute.local_tile(history_1, tl_shape, (row, 0))),
                      thra.partition_D(sX1))
        if cutlass.const_expr(S > 3):
            cute.copy(gasync, thra.partition_S(cute.local_tile(history_2, tl_shape, (row, 0))),
                      thra.partition_D(sX2))
        if cutlass.const_expr(S > 4):
            cute.copy(gasync, thra.partition_S(cute.local_tile(history_3, tl_shape, (row, 0))),
                      thra.partition_D(sX3))
        cute.copy(gasync, thra.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0))),
                  thra.partition_D(sXc))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        fr0 = cute.make_fragment_like(thr.partition_S(sX0))
        cute.copy(catom, thr.partition_S(sX0), fr0)
        x0 = fr0.load().to(Float32)
        sRed[warp, 0] = cute.arch.warp_reduction(
            (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _cute_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 2):
            fr1 = cute.make_fragment_like(thr.partition_S(sX1))
            cute.copy(catom, thr.partition_S(sX1), fr1)
            x1 = fr1.load().to(Float32)
            sRed[warp, 1] = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _cute_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 3):
            fr2 = cute.make_fragment_like(thr.partition_S(sX2))
            cute.copy(catom, thr.partition_S(sX2), fr2)
            x2 = fr2.load().to(Float32)
            sRed[warp, 2] = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _cute_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 4):
            fr3 = cute.make_fragment_like(thr.partition_S(sX3))
            cute.copy(catom, thr.partition_S(sX3), fr3)
            x3 = fr3.load().to(Float32)
            sRed[warp, 3] = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _cute_ADD, threads_in_group=32)
        frc = cute.make_fragment_like(thr.partition_S(sXc))
        cute.copy(catom, thr.partition_S(sXc), frc)
        xc = frc.load().to(Float32)
        sRed[warp, S - 1] = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _cute_ADD, threads_in_group=32)
        cute.arch.barrier()
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, 0]
        inv0 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                               fastmath=True)
        inv1 = Float32(0.0)
        inv2 = Float32(0.0)
        inv3 = Float32(0.0)
        if cutlass.const_expr(S > 2):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 1]
            inv1 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                                   fastmath=True)
        if cutlass.const_expr(S > 3):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 2]
            inv2 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                                   fastmath=True)
        if cutlass.const_expr(S > 4):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 3]
            inv3 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                                   fastmath=True)
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S - 1]
        invc = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                               fastmath=True)

        # ---- router: BF16(x*inv*gamma) then column-parallel W1 dots
        tSgr = thr.partition_S(cute.local_tile(mGr, tl_shape, (0, 0)))
        frgr = cute.make_fragment_like(tSgr)
        cute.copy(catom, tSgr, frgr)
        nf = (xc * invc * frgr.load().to(Float32)).to(BFloat16).to(Float32)
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom, tSw, frw)
            sRed[warp, nr + w] = cute.arch.warp_reduction(
                (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                                     reduction_profile=0),
                _cute_ADD, threads_in_group=32)
        if tidx < W * W:
            sW2[tidx] = router_w2[tidx].to(Float32)
        cute.arch.barrier()
        for w in cutlass.range_constexpr(W):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, nr + w]
            h1 = cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32).to(BFloat16).to(Float32)
            sH[w] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(BFloat16).to(
                Float32)
        cute.arch.barrier()

        hv = Float32(0.0)
        if lane < W:
            hv = sH[lane]
        for w in cutlass.range_constexpr(W):
            wv = Float32(0.0)
            if lane < W:
                wv = sW2[w * W + lane]
            shared_scores[w] = cute.arch.warp_reduction(hv * wv, _cute_ADD,
                                                 threads_in_group=32).to(BFloat16).to(Float32)\
                + static_weight[w].to(Float32)
        cute.arch.barrier()

        for r in cutlass.range_constexpr(R):
            lmax = shared_scores[r * S]
            if cutlass.const_expr(S > 1):
                lmax = _max_fp32(lmax, shared_scores[r * S + 1])
            if cutlass.const_expr(S > 2):
                lmax = _max_fp32(lmax, shared_scores[r * S + 2])
            if cutlass.const_expr(S > 3):
                lmax = _max_fp32(lmax, shared_scores[r * S + 3])
            if cutlass.const_expr(S > 4):
                lmax = _max_fp32(lmax, shared_scores[r * S + 4])
            p0 = cute.math.exp(shared_scores[r * S] - lmax)
            p1 = Float32(0.0)
            p2 = Float32(0.0)
            p3 = Float32(0.0)
            p4 = Float32(0.0)
            if cutlass.const_expr(S > 1):
                p1 = cute.math.exp(shared_scores[r * S + 1] - lmax)
            if cutlass.const_expr(S > 2):
                p2 = cute.math.exp(shared_scores[r * S + 2] - lmax)
            if cutlass.const_expr(S > 3):
                p3 = cute.math.exp(shared_scores[r * S + 3] - lmax)
            if cutlass.const_expr(S > 4):
                p4 = cute.math.exp(shared_scores[r * S + 4] - lmax)
            tot = p0
            if cutlass.const_expr(S > 1):
                tot = tot + p1
            if cutlass.const_expr(S > 2):
                tot = tot + p2
            if cutlass.const_expr(S > 3):
                tot = tot + p3
            if cutlass.const_expr(S > 4):
                tot = tot + p4
            shared_probs[r * S] = p0 / tot
            if cutlass.const_expr(S > 1):
                shared_probs[r * S + 1] = p1 / tot
            if cutlass.const_expr(S > 2):
                shared_probs[r * S + 2] = p2 / tot
            if cutlass.const_expr(S > 3):
                shared_probs[r * S + 3] = p3 / tot
            if cutlass.const_expr(S > 4):
                shared_probs[r * S + 4] = p4 / tot
        cute.arch.barrier()
        if cutlass.const_expr(S == 2):
            for kk in cutlass.range_constexpr(W):
                shared_probs[kk] = shared_probs[kk].to(BFloat16).to(Float32)
            cute.arch.barrier()

        # ---- mix (probabilities come from shared, already BF16-rounded for S=2)
        q00 = shared_probs[0]
        q10 = shared_probs[S]
        q20 = shared_probs[2 * S]
        q30 = shared_probs[3 * S]
        m0 = x0 * (q00 * inv0)
        m1 = Float32(0.0)
        m2 = Float32(0.0)
        m3 = Float32(0.0)
        if cutlass.const_expr(R > 1):
            m1 = x0 * (q10 * inv0)
            m2 = x0 * (q20 * inv0)
            m3 = x0 * (q30 * inv0)
        if cutlass.const_expr(S > 2):
            m0 = m0 + x1 * (shared_probs[1] * inv1)
            if cutlass.const_expr(R > 1):
                m1 = m1 + x1 * (shared_probs[S + 1] * inv1)
                m2 = m2 + x1 * (shared_probs[2 * S + 1] * inv1)
                m3 = m3 + x1 * (shared_probs[3 * S + 1] * inv1)
        if cutlass.const_expr(S > 3):
            m0 = m0 + x2 * (shared_probs[2] * inv2)
            if cutlass.const_expr(R > 1):
                m1 = m1 + x2 * (shared_probs[S + 2] * inv2)
                m2 = m2 + x2 * (shared_probs[2 * S + 2] * inv2)
                m3 = m3 + x2 * (shared_probs[3 * S + 2] * inv2)
        if cutlass.const_expr(S > 4):
            m0 = m0 + x3 * (shared_probs[3] * inv3)
            if cutlass.const_expr(R > 1):
                m1 = m1 + x3 * (shared_probs[S + 3] * inv3)
                m2 = m2 + x3 * (shared_probs[2 * S + 3] * inv3)
                m3 = m3 + x3 * (shared_probs[3 * S + 3] * inv3)
        m0 = m0 + xc * (shared_probs[S - 1] * invc)
        if cutlass.const_expr(R > 1):
            m1 = m1 + xc * (shared_probs[2 * S - 1] * invc)
            m2 = m2 + xc * (shared_probs[3 * S - 1] * invc)
            m3 = m3 + xc * (shared_probs[4 * S - 1] * invc)

        tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom, tSg, frg)
        gs = frg.load().to(Float32)
        mm0 = m0 * gs
        sRed[warp, S] = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _cute_ADD, threads_in_group=32)
        if cutlass.const_expr(R > 1):
            mm1 = m1 * gs
            mm2 = m2 * gs
            mm3 = m3 * gs
            sRed[warp, S + 1] = cute.arch.warp_reduction(
                (mm1 * mm1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _cute_ADD, threads_in_group=32)
            sRed[warp, S + 2] = cute.arch.warp_reduction(
                (mm2 * mm2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _cute_ADD, threads_in_group=32)
            sRed[warp, S + 3] = cute.arch.warp_reduction(
                (mm3 * mm3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _cute_ADD, threads_in_group=32)
        cute.arch.barrier()
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S]
        io0 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                              fastmath=True)
        if cutlass.const_expr(R > 1):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + 1]
            io1 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                                  fastmath=True)
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + 2]
            io2 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                                  fastmath=True)
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + 3]
            io3 = cute.math.rsqrt(cute.arch.warp_reduction(v, _cute_ADD, threads_in_group=32) / _cute_D + _cute_EPS,
                                  fastmath=True)
            if cutlass.const_expr(S == 4):
                mm1 = mm1.to(BFloat16).to(Float32)
                mm2 = mm2.to(BFloat16).to(Float32)
                mm3 = mm3.to(BFloat16).to(Float32)
        if cutlass.const_expr(S == 4):
            mm0 = mm0.to(BFloat16).to(Float32)

        tO0 = thr.partition_D(cute.local_tile(output_0, tl_shape, (row, 0)))
        frO0 = cute.make_fragment_like(tO0)
        gp0 = cute.make_fragment_like(tSg)
        cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (0, 0))), gp0)
        frO0.store((xc + (mm0 * io0) * gp0.load().to(Float32)).to(BFloat16))
        cute.copy(catom, frO0, tO0)
        if cutlass.const_expr(R > 1):
            tO1 = thr.partition_D(cute.local_tile(output_1, tl_shape, (row, 0)))
            frO1 = cute.make_fragment_like(tO1)
            gp1 = cute.make_fragment_like(tSg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (1, 0))), gp1)
            frO1.store((xc + (mm1 * io1) * gp1.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO1, tO1)
            tO2 = thr.partition_D(cute.local_tile(output_2, tl_shape, (row, 0)))
            frO2 = cute.make_fragment_like(tO2)
            gp2 = cute.make_fragment_like(tSg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (2, 0))), gp2)
            frO2.store((xc + (mm2 * io2) * gp2.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO2, tO2)
            tO3 = thr.partition_D(cute.local_tile(output_3, tl_shape, (row, 0)))
            frO3 = cute.make_fragment_like(tO3)
            gp3 = cute.make_fragment_like(tSg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (3, 0))), gp3)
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
        tl_shape = (1, _cute_D)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _cute_D), stride=(_cute_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _cute_D), stride=(_cute_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _cute_D), stride=(_cute_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _cute_D), stride=(_cute_D, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _cute_D), stride=(_cute_D, 1)))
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


def _cute_get_fused(S, R, threads):
    key = ('fused', S, R, threads)
    if key not in _cute_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _cute_make_fused(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _cute_COMPILED[key] = cute.compile(
            launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b,
            ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, Int32(1), stream)
    return _cute_COMPILED[key]


@triton.jit
def _cute_router_kernel(X, G1, W1, W2, ST, OUT, M,
                   S: tl.constexpr, R: tl.constexpr, W: tl.constexpr,
                   BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    """RMSNorm -> W1 -> GELU -> W2 -> softmax.

    Four independent k-accumulators so the MMA dependency chain is 1/4 as long (a single chain made this kernel latency-
    bound at ~20 us for every M).
    """
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    ss = tl.zeros((BM,), tl.float32)
    for k0 in range(0, 4096, BK):
        cols = k0 + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * 4096 + cols[None, :], rmask[:, None], other=0.0).to(tl.float32)
        ss += tl.sum(x * x, 1)
    inv = tl.rsqrt(ss * (1.0 / 4096) + 1e-6)
    nb = tl.arange(0, BN)
    nmask = nb < W
    acc0 = tl.zeros((BM, BN), tl.float32)
    acc1 = tl.zeros((BM, BN), tl.float32)
    acc2 = tl.zeros((BM, BN), tl.float32)
    acc3 = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, 1024, BK):
        cols = k0 + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * 4096 + cols[None, :], rmask[:, None], other=0.0).to(tl.float32)
        g = tl.load(G1 + cols).to(tl.float32)
        gb = (g + 1.0).to(tl.bfloat16).to(tl.float32)
        norm = (x * inv[:, None] * gb[None, :]).to(tl.bfloat16)
        w1 = tl.load(W1 + nb[:, None] * 4096 + cols[None, :], nmask[:, None], other=0.0)
        acc0 = tl.dot(norm, tl.trans(w1), acc0)
    for k0 in range(1024, 2048, BK):
        cols = k0 + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * 4096 + cols[None, :], rmask[:, None], other=0.0).to(tl.float32)
        g = tl.load(G1 + cols).to(tl.float32)
        gb = (g + 1.0).to(tl.bfloat16).to(tl.float32)
        norm = (x * inv[:, None] * gb[None, :]).to(tl.bfloat16)
        w1 = tl.load(W1 + nb[:, None] * 4096 + cols[None, :], nmask[:, None], other=0.0)
        acc1 = tl.dot(norm, tl.trans(w1), acc1)
    for k0 in range(2048, 3072, BK):
        cols = k0 + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * 4096 + cols[None, :], rmask[:, None], other=0.0).to(tl.float32)
        g = tl.load(G1 + cols).to(tl.float32)
        gb = (g + 1.0).to(tl.bfloat16).to(tl.float32)
        norm = (x * inv[:, None] * gb[None, :]).to(tl.bfloat16)
        w1 = tl.load(W1 + nb[:, None] * 4096 + cols[None, :], nmask[:, None], other=0.0)
        acc2 = tl.dot(norm, tl.trans(w1), acc2)
    for k0 in range(3072, 4096, BK):
        cols = k0 + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * 4096 + cols[None, :], rmask[:, None], other=0.0).to(tl.float32)
        g = tl.load(G1 + cols).to(tl.float32)
        gb = (g + 1.0).to(tl.bfloat16).to(tl.float32)
        norm = (x * inv[:, None] * gb[None, :]).to(tl.bfloat16)
        w1 = tl.load(W1 + nb[:, None] * 4096 + cols[None, :], nmask[:, None], other=0.0)
        acc3 = tl.dot(norm, tl.trans(w1), acc3)
    h1 = (acc0 + acc1 + acc2 + acc3).to(tl.bfloat16).to(tl.float32)
    h2 = (h1 * 0.5 * (1.0 + libdevice.erf(h1 * 0.7071067811865476))).to(tl.bfloat16)
    # tl.dot(h2, w2t)[m, n] = sum_j h2[m, j] * W2[n, j]: load W2 transposed
    w2t = tl.load(W2 + nb[None, :] * W + nb[:, None], nmask[None, :] & nmask[:, None], other=0.0)
    sc = tl.dot(h2, w2t).to(tl.bfloat16).to(tl.float32)
    cidx = tl.arange(0, BN)
    for r in tl.static_range(R):
        mx = tl.full((BM,), -float('inf'), tl.float32)
        for s in tl.static_range(S):
            col = r * S + s
            lg = tl.sum(tl.where(cidx[None, :] == col, sc, 0.0), 1) + tl.load(ST + col).to(tl.float32)
            mx = tl.maximum(mx, lg)
        tot = tl.zeros((BM,), tl.float32)
        for s in tl.static_range(S):
            col = r * S + s
            lg = tl.sum(tl.where(cidx[None, :] == col, sc, 0.0), 1) + tl.load(ST + col).to(tl.float32)
            tot += tl.exp(lg - mx)
        for s in tl.static_range(S):
            col = r * S + s
            lg = tl.sum(tl.where(cidx[None, :] == col, sc, 0.0), 1) + tl.load(ST + col).to(tl.float32)
            p = tl.exp(lg - mx) / tot
            if S == 2:
                p = p.to(tl.bfloat16).to(tl.float32)
            tl.store(OUT + rows * W + col, p, rmask)


_cute_ROUTER_BM = 32


class _cute_Plan:
    """One prepared invocation: weights/gammas/workspaces fixed, zero-arg call."""

    def __init__(self, current, history, weights, clock, compile_mix=True):
        roles, sources = weights['static_weight'].shape
        self.R, self.S = int(roles), int(sources)
        self.x = current.contiguous().view(-1, _cute_D)
        self.M = self.x.shape[0]
        self.W = self.R * self.S
        dev = self.x.device
        hist = [h.contiguous().view(-1, _cute_D) for h in history]
        self.hs = hist + [self.x] * (4 - len(hist))
        if len(hist) != self.S - 1:
            raise ValueError('history length does not match source count')
        self.probs = torch.empty((self.M, self.W), dtype=torch.float32, device=dev)
        self.outs = [torch.empty_like(self.x) for _ in range(self.R)]
        self.out4 = self.outs + [self.outs[0]] * (4 - self.R)
        self.gs = weights['source_gain'].contiguous().view(1, _cute_D)
        self.gp = weights['post_gain'].contiguous().view(self.R, _cute_D)
        self.rn = weights['router_norm'].contiguous()
        self.w1 = weights['router_w1'].contiguous()
        self.w2 = weights['router_w2'].contiguous()
        self.st = weights['static_weight'].contiguous()
        self.mix = None
        self.mix_kind = None
        self.pipe_ctas = None
        if compile_mix and self.M > self.fused_max_rows:
            kind = _cute_mix_kind(self.S, self.R)
            self.mix_kind = kind
            if kind == 'pipe':
                self.mix = _cute_get_mix_pipe(self.S, self.R, _cute_MIX_THREADS)
                self.pipe_ctas = min(_cute_pipe_ctas(), self.M)
            elif kind == 'lean':
                self.mix = _cute_get_mix_lean(self.S, self.R, _cute_MIX_THREADS)
            else:
                self.mix = _cute_get_mix(self.S, self.R, _cute_MIX_THREADS)
        self.grn = weights['router_gain'].contiguous().view(1, _cute_D)
        self.w2flat = self.w2.view(-1)
        self.stflat = self.st.view(-1)
        self.fused = None
        if compile_mix and self.M <= self.fused_max_rows:
            self._select_fused()
        self._ptr = {}
        self._current = current
        self._clock = clock

    def _select_fused(self):
        """Fused route for M <= FUSED_MAX_M; the M>=256 rows use the measured
        two-phase occupancy kernel (OCC_FUSED)."""
        occ = _cute_OCC_FUSED.get((self.S, self.R)) if self.M >= 256 else None
        if occ is not None:
            self.fused = _cute_get_fused_lean(self.S, self.R, occ)
        else:
            self.fused = _cute_get_fused(self.S, self.R, _cute_MIX_THREADS)

    def _p(self, t, dt):
        key = (id(t), dt)
        if key not in self._ptr:
            self._ptr[key] = make_ptr(dt, t.data_ptr())
        return self._ptr[key]

    def __call__(self):
        from cuda.bindings.driver import CUstream
        stream = torch.cuda.current_stream().cuda_stream
        S, R, W, M = self.S, self.R, self.W, self.M
        if self.fused is not None:
            bf = BFloat16
            self.fused(self._p(self.hs[0], bf), self._p(self.hs[1], bf),
                       self._p(self.hs[2], bf), self._p(self.hs[3], bf),
                       self._p(self.x, bf), self._p(self.grn, bf), self._p(self.w1, bf),
                       self._p(self.w2flat, bf), self._p(self.stflat, bf),
                       self._p(self.gs, bf), self._p(self.gp, bf),
                       self._p(self.out4[0], bf), self._p(self.out4[1], bf),
                       self._p(self.out4[2], bf), self._p(self.out4[3], bf),
                       Int32(M), CUstream(stream))
            return tuple(o.view_as(self._current) for o in self.out4)
        _cute_router_kernel[(triton.cdiv(M, _cute_ROUTER_BM),)](
            self.x, self.rn, self.w1, self.w2, self.st, self.probs, M,
            S=S, R=R, W=W, BM=_cute_ROUTER_BM, BK=256, BN=16 if W <= 16 else 32,
            num_warps=4, num_stages=3)
        bf, f32 = BFloat16, Float32
        args = (self._p(self.hs[0], bf), self._p(self.hs[1], bf),
                self._p(self.hs[2], bf), self._p(self.hs[3], bf),
                self._p(self.x, bf), self._p(self.probs, f32),
                self._p(self.gs, bf), self._p(self.gp, bf),
                self._p(self.out4[0], bf), self._p(self.out4[1], bf),
                self._p(self.out4[2], bf), self._p(self.out4[3], bf))
        if self.mix_kind == 'pipe':
            self.mix(*args, Int32(M), Int32(self.pipe_ctas), CUstream(stream))
        else:
            self.mix(*args, Int32(M), CUstream(stream))
        return tuple(o.view_as(self._current) for o in self.out4)


_fused2_OCC_FUSED2 = {(3, 4): 256, (4, 4): 256, (5, 4): 256}


_fused2_COMPILED = {}


_fused2_D = _cute_D


_fused2_ADD = _cute_ADD


_fused2_EPS = _cute_EPS


def _fused2_make_fused2_lean(S, R, threads=512, keep_mm=True):
    """Warp-per-channel router + two-phase mix/writeback, sources re-read from
    shared."""
    vec = 8
    nvec = _fused2_D // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + R
    slots = nr + W
    rounds = (W + warps - 1) // warps
    smem_bytes = S * _fused2_D * 2 + warps * slots * 4 + 3 * W * 4

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_0: cute.Tensor, output_1: cute.Tensor, output_2: cute.Tensor, output_3: cute.Tensor,
               view: cute.Layout, tl_shape: cute.Shape, view32: cute.Layout,
               tl_shape32: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((warps, slots)), byte_alignment=4)
        sX = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((S, _fused2_D), order=(1, 0)),
                                  byte_alignment=16)
        sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_probs = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=128)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        thra = tiled_a.get_slice(tidx)
        tiled_w = cute.make_tiled_copy(catom, view32, tl_shape32)
        thrw = tiled_w.get_slice(lane)
        srcs = [history_0, history_1, history_2, history_3][:S - 1] + [current_tensor]

        # ---- stage every source row in shared with async copies
        for i in cutlass.range_constexpr(S):
            cute.copy(gasync, thra.partition_S(cute.local_tile(srcs[i], tl_shape, (row, 0))),
                      thra.partition_D(cute.local_tile(sX, tl_shape, (i, 0))))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        # ---- phase B: row sums of squares; every source fragment dies here
        for i in cutlass.range_constexpr(S):
            tile = cute.local_tile(sX, tl_shape, (i, 0))
            fr = cute.make_fragment_like(thr.partition_S(tile))
            cute.copy(catom, thr.partition_S(tile), fr)
            x = fr.load().to(Float32)
            sRed[warp, i] = cute.arch.warp_reduction(
                (x * x).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0), _fused2_ADD, threads_in_group=32)
        cute.arch.barrier()
        inv = []
        for i in cutlass.range_constexpr(S):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, i]
            inv.append(cute.math.rsqrt(
                cute.arch.warp_reduction(v, _fused2_ADD, threads_in_group=32) / _fused2_D + _fused2_EPS,
                fastmath=True))

        # ---- router channel projection: one warp per channel (parent schedule)
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                twA = thrw.partition_S(cute.local_tile(router_w1, tl_shape32, (w, 0)))
                fwA = cute.make_fragment_like(twA)
                cute.copy(catom, twA, fwA)
                txA = thrw.partition_S(cute.local_tile(sX, tl_shape32, (S - 1, 0)))
                fxA = cute.make_fragment_like(txA)
                cute.copy(catom, txA, fxA)
                tgA = thrw.partition_S(cute.local_tile(mGr, tl_shape32, (0, 0)))
                fgA = cute.make_fragment_like(tgA)
                cute.copy(catom, tgA, fgA)
                nfA = (fxA.load().to(Float32) * inv[S - 1] * fgA.load().to(Float32)).to(
                    BFloat16).to(Float32)
                acc = cute.arch.warp_reduction(
                    (nfA * fwA.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                          init_val=Float32(0.0),
                                                          reduction_profile=0),
                    _fused2_ADD, threads_in_group=32)
                twB = thrw.partition_S(cute.local_tile(router_w1, tl_shape32, (w, 1)))
                fwB = cute.make_fragment_like(twB)
                cute.copy(catom, twB, fwB)
                txB = thrw.partition_S(cute.local_tile(sX, tl_shape32, (S - 1, 1)))
                fxB = cute.make_fragment_like(txB)
                cute.copy(catom, txB, fxB)
                tgB = thrw.partition_S(cute.local_tile(mGr, tl_shape32, (0, 1)))
                fgB = cute.make_fragment_like(tgB)
                cute.copy(catom, tgB, fgB)
                nfB = (fxB.load().to(Float32) * inv[S - 1] * fgB.load().to(Float32)).to(
                    BFloat16).to(Float32)
                acc = acc + cute.arch.warp_reduction(
                    (nfB * fwB.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                          init_val=Float32(0.0),
                                                          reduction_profile=0),
                    _fused2_ADD, threads_in_group=32)
                twC = thrw.partition_S(cute.local_tile(router_w1, tl_shape32, (w, 2)))
                fwC = cute.make_fragment_like(twC)
                cute.copy(catom, twC, fwC)
                txC = thrw.partition_S(cute.local_tile(sX, tl_shape32, (S - 1, 2)))
                fxC = cute.make_fragment_like(txC)
                cute.copy(catom, txC, fxC)
                tgC = thrw.partition_S(cute.local_tile(mGr, tl_shape32, (0, 2)))
                fgC = cute.make_fragment_like(tgC)
                cute.copy(catom, tgC, fgC)
                nfC = (fxC.load().to(Float32) * inv[S - 1] * fgC.load().to(Float32)).to(
                    BFloat16).to(Float32)
                acc = acc + cute.arch.warp_reduction(
                    (nfC * fwC.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                          init_val=Float32(0.0),
                                                          reduction_profile=0),
                    _fused2_ADD, threads_in_group=32)
                twD = thrw.partition_S(cute.local_tile(router_w1, tl_shape32, (w, 3)))
                fwD = cute.make_fragment_like(twD)
                cute.copy(catom, twD, fwD)
                txD = thrw.partition_S(cute.local_tile(sX, tl_shape32, (S - 1, 3)))
                fxD = cute.make_fragment_like(txD)
                cute.copy(catom, txD, fxD)
                tgD = thrw.partition_S(cute.local_tile(mGr, tl_shape32, (0, 3)))
                fgD = cute.make_fragment_like(tgD)
                cute.copy(catom, tgD, fgD)
                nfD = (fxD.load().to(Float32) * inv[S - 1] * fgD.load().to(Float32)).to(
                    BFloat16).to(Float32)
                acc = acc + cute.arch.warp_reduction(
                    (nfD * fwD.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                          init_val=Float32(0.0),
                                                          reduction_profile=0),
                    _fused2_ADD, threads_in_group=32)
                h1 = acc.to(BFloat16).to(Float32)
                sH[w] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
        cute.arch.barrier()

        # ---- W2 GEMV: one warp per output channel, lane j holds h2[j]
        hv = Float32(0.0)
        if lane < W:
            hv = sH[lane]
        for rd in cutlass.range_constexpr(rounds):
            w2 = rd * warps + warp
            if w2 < W:
                wv = Float32(0.0)
                if lane < W:
                    wv = router_w2[w2 * W + lane].to(Float32)
                shared_scores[w2] = cute.arch.warp_reduction(hv * wv, _fused2_ADD,
                                                      threads_in_group=32).to(BFloat16).to(
                    Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax per role (one warp; the values are uniform per row)
        if warp == 0:
            for r in cutlass.range_constexpr(R):
                lmax = shared_scores[r * S]
                if cutlass.const_expr(S > 1):
                    lmax = _max_fp32(lmax, shared_scores[r * S + 1])
                if cutlass.const_expr(S > 2):
                    lmax = _max_fp32(lmax, shared_scores[r * S + 2])
                if cutlass.const_expr(S > 3):
                    lmax = _max_fp32(lmax, shared_scores[r * S + 3])
                if cutlass.const_expr(S > 4):
                    lmax = _max_fp32(lmax, shared_scores[r * S + 4])
                p0 = cute.math.exp(shared_scores[r * S] - lmax)
                p1 = Float32(0.0)
                p2 = Float32(0.0)
                p3 = Float32(0.0)
                p4 = Float32(0.0)
                if cutlass.const_expr(S > 1):
                    p1 = cute.math.exp(shared_scores[r * S + 1] - lmax)
                if cutlass.const_expr(S > 2):
                    p2 = cute.math.exp(shared_scores[r * S + 2] - lmax)
                if cutlass.const_expr(S > 3):
                    p3 = cute.math.exp(shared_scores[r * S + 3] - lmax)
                if cutlass.const_expr(S > 4):
                    p4 = cute.math.exp(shared_scores[r * S + 4] - lmax)
                tot = p0
                if cutlass.const_expr(S > 1):
                    tot = tot + p1
                if cutlass.const_expr(S > 2):
                    tot = tot + p2
                if cutlass.const_expr(S > 3):
                    tot = tot + p3
                if cutlass.const_expr(S > 4):
                    tot = tot + p4
                shared_probs[r * S] = p0 / tot
                if cutlass.const_expr(S > 1):
                    shared_probs[r * S + 1] = p1 / tot
                if cutlass.const_expr(S > 2):
                    shared_probs[r * S + 2] = p2 / tot
                if cutlass.const_expr(S > 3):
                    shared_probs[r * S + 3] = p3 / tot
                if cutlass.const_expr(S > 4):
                    shared_probs[r * S + 4] = p4 / tot
        cute.arch.barrier()
        if cutlass.const_expr(S == 2):
            for kk in cutlass.range_constexpr(W):
                shared_probs[kk] = shared_probs[kk].to(BFloat16).to(Float32)
            cute.arch.barrier()

        # ---- mix: reload each source from shared once, R accumulators live
        m = []
        for r in cutlass.range_constexpr(R):
            m.append(Float32(0.0))
        for i in cutlass.range_constexpr(S):
            tile = cute.local_tile(sX, tl_shape, (i, 0))
            fr = cute.make_fragment_like(thr.partition_S(tile))
            cute.copy(catom, thr.partition_S(tile), fr)
            x = fr.load().to(Float32)
            for r in cutlass.range_constexpr(R):
                m[r] = m[r] + x * (shared_probs[r * S + i] * inv[i])

        # ---- output norms from the FP32 mixed value
        tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom, tSg, frg)
        gs = frg.load().to(Float32)
        mm = []
        for r in cutlass.range_constexpr(R):
            mv = m[r] * gs
            mm.append(mv)
            sRed[warp, S + r] = cute.arch.warp_reduction(
                (mv * mv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0), _fused2_ADD, threads_in_group=32)
        cute.arch.barrier()
        io = []
        for r in cutlass.range_constexpr(R):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + r]
            io.append(cute.math.rsqrt(
                cute.arch.warp_reduction(v, _fused2_ADD, threads_in_group=32) / _fused2_D + _fused2_EPS,
                fastmath=True))
        if cutlass.const_expr(S == 4):
            for r in cutlass.range_constexpr(R):
                mm[r] = mm[r].to(BFloat16).to(Float32)

        # ---- writeback; current is re-read from shared, mm kept (or recomputed)
        txc = cute.local_tile(sX, tl_shape, (S - 1, 0))
        frc = cute.make_fragment_like(thr.partition_S(txc))
        cute.copy(catom, thr.partition_S(txc), frc)
        xc = frc.load().to(Float32)
        outs = [output_0, output_1, output_2, output_3][:R]
        for r in cutlass.range_constexpr(R):
            mv = mm[r]
            if cutlass.const_expr(not keep_mm):
                mv = m[r] * gs
                if cutlass.const_expr(S == 4):
                    mv = mv.to(BFloat16).to(Float32)
            tO = thr.partition_D(cute.local_tile(outs[r], tl_shape, (row, 0)))
            frO = cute.make_fragment_like(tO)
            gp = cute.make_fragment_like(frg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (r, 0))), gp)
            frO.store((xc + (mv * io[r]) * gp.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO, tO)

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer, w2p: cute.Pointer,
               stp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               o0p: cute.Pointer, o1p: cute.Pointer, o2p: cute.Pointer, o3p: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _fused2_D)
        view32 = cute.make_layout(((32, 1), (8, 4)), stride=((8, 1), (1, 32 * 8)))
        tl_shape32 = (1, 1024)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _fused2_D), stride=(_fused2_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _fused2_D), stride=(_fused2_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _fused2_D), stride=(_fused2_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _fused2_D), stride=(_fused2_D, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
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
            view32,
            tl_shape32,
        ).launch(grid=[M, 1, 1], block=[threads, 1, 1], smem=smem_bytes, stream=stream)

    return launch


def _fused2_get_fused2_lean(S, R, threads):
    key = ('fused2lean', S, R, threads)
    if key not in _fused2_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _fused2_make_fused2_lean(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _fused2_COMPILED[key] = cute.compile(
            launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b,
            ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, Int32(1), stream)
    return _fused2_COMPILED[key]


def _fused2_make_fused2(S, R, threads=512):
    vec = 8
    nvec = _fused2_D // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + R
    slots = nr + W
    rounds = (W + warps - 1) // warps
    smem_bytes = S * _fused2_D * 2 + warps * slots * 4 + 3 * W * 4

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_0: cute.Tensor, output_1: cute.Tensor, output_2: cute.Tensor, output_3: cute.Tensor,
               view: cute.Layout, tl_shape: cute.Shape, view32: cute.Layout,
               tl_shape32: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((warps, slots)), byte_alignment=4)
        sX0 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _fused2_D), order=(1, 0)),
                                   byte_alignment=16)
        sXc = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _fused2_D), order=(1, 0)),
                                   byte_alignment=16)
        if cutlass.const_expr(S > 2):
            sX1 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _fused2_D), order=(1, 0)),
                                       byte_alignment=16)
        if cutlass.const_expr(S > 3):
            sX2 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _fused2_D), order=(1, 0)),
                                       byte_alignment=16)
        if cutlass.const_expr(S > 4):
            sX3 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _fused2_D), order=(1, 0)),
                                       byte_alignment=16)
        sH = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        shared_probs = smem.allocate_tensor(Float32, cute.make_layout((W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=128)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        thra = tiled_a.get_slice(tidx)
        tiled_w = cute.make_tiled_copy(catom, view32, tl_shape32)
        thrw = tiled_w.get_slice(lane)

        # ---- stage sources in shared, row sums of squares
        cute.copy(gasync, thra.partition_S(cute.local_tile(history_0, tl_shape, (row, 0))),
                  thra.partition_D(sX0))
        if cutlass.const_expr(S > 2):
            cute.copy(gasync, thra.partition_S(cute.local_tile(history_1, tl_shape, (row, 0))),
                      thra.partition_D(sX1))
        if cutlass.const_expr(S > 3):
            cute.copy(gasync, thra.partition_S(cute.local_tile(history_2, tl_shape, (row, 0))),
                      thra.partition_D(sX2))
        if cutlass.const_expr(S > 4):
            cute.copy(gasync, thra.partition_S(cute.local_tile(history_3, tl_shape, (row, 0))),
                      thra.partition_D(sX3))
        cute.copy(gasync, thra.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0))),
                  thra.partition_D(sXc))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        fr0 = cute.make_fragment_like(thr.partition_S(sX0))
        cute.copy(catom, thr.partition_S(sX0), fr0)
        x0 = fr0.load().to(Float32)
        sRed[warp, 0] = cute.arch.warp_reduction(
            (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _fused2_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 2):
            fr1 = cute.make_fragment_like(thr.partition_S(sX1))
            cute.copy(catom, thr.partition_S(sX1), fr1)
            x1 = fr1.load().to(Float32)
            sRed[warp, 1] = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _fused2_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 3):
            fr2 = cute.make_fragment_like(thr.partition_S(sX2))
            cute.copy(catom, thr.partition_S(sX2), fr2)
            x2 = fr2.load().to(Float32)
            sRed[warp, 2] = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _fused2_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 4):
            fr3 = cute.make_fragment_like(thr.partition_S(sX3))
            cute.copy(catom, thr.partition_S(sX3), fr3)
            x3 = fr3.load().to(Float32)
            sRed[warp, 3] = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _fused2_ADD, threads_in_group=32)
        frc = cute.make_fragment_like(thr.partition_S(sXc))
        cute.copy(catom, thr.partition_S(sXc), frc)
        xc = frc.load().to(Float32)
        sRed[warp, S - 1] = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _fused2_ADD, threads_in_group=32)
        cute.arch.barrier()
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, 0]
        inv0 = cute.math.rsqrt(cute.arch.warp_reduction(v, _fused2_ADD, threads_in_group=32) / _fused2_D + _fused2_EPS,
                               fastmath=True)
        inv1 = Float32(0.0)
        inv2 = Float32(0.0)
        inv3 = Float32(0.0)
        if cutlass.const_expr(S > 2):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 1]
            inv1 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _fused2_ADD, threads_in_group=32) / _fused2_D + _fused2_EPS,
                fastmath=True,
            )
        if cutlass.const_expr(S > 3):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 2]
            inv2 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _fused2_ADD, threads_in_group=32) / _fused2_D + _fused2_EPS,
                fastmath=True,
            )
        if cutlass.const_expr(S > 4):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 3]
            inv3 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _fused2_ADD, threads_in_group=32) / _fused2_D + _fused2_EPS,
                fastmath=True,
            )
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S - 1]
        invc = cute.math.rsqrt(cute.arch.warp_reduction(v, _fused2_ADD, threads_in_group=32) / _fused2_D + _fused2_EPS,
                               fastmath=True)

        # ---- router channel projection: one warp per channel
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                twA = thrw.partition_S(cute.local_tile(router_w1, tl_shape32, (w, 0)))
                fwA = cute.make_fragment_like(twA)
                cute.copy(catom, twA, fwA)
                txA = thrw.partition_S(cute.local_tile(sXc, tl_shape32, (0, 0)))
                fxA = cute.make_fragment_like(txA)
                cute.copy(catom, txA, fxA)
                tgA = thrw.partition_S(cute.local_tile(mGr, tl_shape32, (0, 0)))
                fgA = cute.make_fragment_like(tgA)
                cute.copy(catom, tgA, fgA)
                nfA = (fxA.load().to(Float32) * invc * fgA.load().to(Float32)).to(BFloat16).to(
                    Float32)
                acc = cute.arch.warp_reduction(
                    (nfA * fwA.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                          init_val=Float32(0.0),
                                                          reduction_profile=0),
                    _fused2_ADD, threads_in_group=32)
                twB = thrw.partition_S(cute.local_tile(router_w1, tl_shape32, (w, 1)))
                fwB = cute.make_fragment_like(twB)
                cute.copy(catom, twB, fwB)
                txB = thrw.partition_S(cute.local_tile(sXc, tl_shape32, (0, 1)))
                fxB = cute.make_fragment_like(txB)
                cute.copy(catom, txB, fxB)
                tgB = thrw.partition_S(cute.local_tile(mGr, tl_shape32, (0, 1)))
                fgB = cute.make_fragment_like(tgB)
                cute.copy(catom, tgB, fgB)
                nfB = (fxB.load().to(Float32) * invc * fgB.load().to(Float32)).to(BFloat16).to(
                    Float32)
                acc = acc + cute.arch.warp_reduction(
                    (nfB * fwB.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                          init_val=Float32(0.0),
                                                          reduction_profile=0),
                    _fused2_ADD, threads_in_group=32)
                twC = thrw.partition_S(cute.local_tile(router_w1, tl_shape32, (w, 2)))
                fwC = cute.make_fragment_like(twC)
                cute.copy(catom, twC, fwC)
                txC = thrw.partition_S(cute.local_tile(sXc, tl_shape32, (0, 2)))
                fxC = cute.make_fragment_like(txC)
                cute.copy(catom, txC, fxC)
                tgC = thrw.partition_S(cute.local_tile(mGr, tl_shape32, (0, 2)))
                fgC = cute.make_fragment_like(tgC)
                cute.copy(catom, tgC, fgC)
                nfC = (fxC.load().to(Float32) * invc * fgC.load().to(Float32)).to(BFloat16).to(
                    Float32)
                acc = acc + cute.arch.warp_reduction(
                    (nfC * fwC.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                          init_val=Float32(0.0),
                                                          reduction_profile=0),
                    _fused2_ADD, threads_in_group=32)
                twD = thrw.partition_S(cute.local_tile(router_w1, tl_shape32, (w, 3)))
                fwD = cute.make_fragment_like(twD)
                cute.copy(catom, twD, fwD)
                txD = thrw.partition_S(cute.local_tile(sXc, tl_shape32, (0, 3)))
                fxD = cute.make_fragment_like(txD)
                cute.copy(catom, txD, fxD)
                tgD = thrw.partition_S(cute.local_tile(mGr, tl_shape32, (0, 3)))
                fgD = cute.make_fragment_like(tgD)
                cute.copy(catom, tgD, fgD)
                nfD = (fxD.load().to(Float32) * invc * fgD.load().to(Float32)).to(BFloat16).to(
                    Float32)
                acc = acc + cute.arch.warp_reduction(
                    (nfD * fwD.load().to(Float32)).reduce(cute.ReductionOp.ADD,
                                                          init_val=Float32(0.0),
                                                          reduction_profile=0),
                    _fused2_ADD, threads_in_group=32)
                h1 = acc.to(BFloat16).to(Float32)
                sH[w] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
        cute.arch.barrier()

        # ---- W2 GEMV: one warp per output channel, lane j holds h2[j]
        hv = Float32(0.0)
        if lane < W:
            hv = sH[lane]
        for rd in cutlass.range_constexpr(rounds):
            w2 = rd * warps + warp
            if w2 < W:
                wv = Float32(0.0)
                if lane < W:
                    wv = router_w2[w2 * W + lane].to(Float32)
                shared_scores[w2] = cute.arch.warp_reduction(hv * wv, _fused2_ADD,
                                                      threads_in_group=32).to(BFloat16).to(
                    Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax per role (one warp; the values are uniform per row)
        if warp == 0:
            for r in cutlass.range_constexpr(R):
                lmax = shared_scores[r * S]
                if cutlass.const_expr(S > 1):
                    lmax = _max_fp32(lmax, shared_scores[r * S + 1])
                if cutlass.const_expr(S > 2):
                    lmax = _max_fp32(lmax, shared_scores[r * S + 2])
                if cutlass.const_expr(S > 3):
                    lmax = _max_fp32(lmax, shared_scores[r * S + 3])
                if cutlass.const_expr(S > 4):
                    lmax = _max_fp32(lmax, shared_scores[r * S + 4])
                p0 = cute.math.exp(shared_scores[r * S] - lmax)
                p1 = Float32(0.0)
                p2 = Float32(0.0)
                p3 = Float32(0.0)
                p4 = Float32(0.0)
                if cutlass.const_expr(S > 1):
                    p1 = cute.math.exp(shared_scores[r * S + 1] - lmax)
                if cutlass.const_expr(S > 2):
                    p2 = cute.math.exp(shared_scores[r * S + 2] - lmax)
                if cutlass.const_expr(S > 3):
                    p3 = cute.math.exp(shared_scores[r * S + 3] - lmax)
                if cutlass.const_expr(S > 4):
                    p4 = cute.math.exp(shared_scores[r * S + 4] - lmax)
                tot = p0
                if cutlass.const_expr(S > 1):
                    tot = tot + p1
                if cutlass.const_expr(S > 2):
                    tot = tot + p2
                if cutlass.const_expr(S > 3):
                    tot = tot + p3
                if cutlass.const_expr(S > 4):
                    tot = tot + p4
                shared_probs[r * S] = p0 / tot
                if cutlass.const_expr(S > 1):
                    shared_probs[r * S + 1] = p1 / tot
                if cutlass.const_expr(S > 2):
                    shared_probs[r * S + 2] = p2 / tot
                if cutlass.const_expr(S > 3):
                    shared_probs[r * S + 3] = p3 / tot
                if cutlass.const_expr(S > 4):
                    shared_probs[r * S + 4] = p4 / tot
        cute.arch.barrier()
        if cutlass.const_expr(S == 2):
            for kk in cutlass.range_constexpr(W):
                shared_probs[kk] = shared_probs[kk].to(BFloat16).to(Float32)
            cute.arch.barrier()

        # ---- mix (identical to the verified kernel, probabilities from shared)
        q00 = shared_probs[0]
        q10 = shared_probs[S]
        q20 = shared_probs[2 * S]
        q30 = shared_probs[3 * S]
        m0 = x0 * (q00 * inv0)
        m1 = Float32(0.0)
        m2 = Float32(0.0)
        m3 = Float32(0.0)
        if cutlass.const_expr(R > 1):
            m1 = x0 * (q10 * inv0)
            m2 = x0 * (q20 * inv0)
            m3 = x0 * (q30 * inv0)
        if cutlass.const_expr(S > 2):
            m0 = m0 + x1 * (shared_probs[1] * inv1)
            if cutlass.const_expr(R > 1):
                m1 = m1 + x1 * (shared_probs[S + 1] * inv1)
                m2 = m2 + x1 * (shared_probs[2 * S + 1] * inv1)
                m3 = m3 + x1 * (shared_probs[3 * S + 1] * inv1)
        if cutlass.const_expr(S > 3):
            m0 = m0 + x2 * (shared_probs[2] * inv2)
            if cutlass.const_expr(R > 1):
                m1 = m1 + x2 * (shared_probs[S + 2] * inv2)
                m2 = m2 + x2 * (shared_probs[2 * S + 2] * inv2)
                m3 = m3 + x2 * (shared_probs[3 * S + 2] * inv2)
        if cutlass.const_expr(S > 4):
            m0 = m0 + x3 * (shared_probs[3] * inv3)
            if cutlass.const_expr(R > 1):
                m1 = m1 + x3 * (shared_probs[S + 3] * inv3)
                m2 = m2 + x3 * (shared_probs[2 * S + 3] * inv3)
                m3 = m3 + x3 * (shared_probs[3 * S + 3] * inv3)
        m0 = m0 + xc * (shared_probs[S - 1] * invc)
        if cutlass.const_expr(R > 1):
            m1 = m1 + xc * (shared_probs[2 * S - 1] * invc)
            m2 = m2 + xc * (shared_probs[3 * S - 1] * invc)
            m3 = m3 + xc * (shared_probs[4 * S - 1] * invc)

        tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom, tSg, frg)
        gs = frg.load().to(Float32)
        mm0 = m0 * gs
        sRed[warp, S] = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _fused2_ADD, threads_in_group=32)
        if cutlass.const_expr(R > 1):
            mm1 = m1 * gs
            mm2 = m2 * gs
            mm3 = m3 * gs
            sRed[warp, S + 1] = cute.arch.warp_reduction(
                (mm1 * mm1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _fused2_ADD, threads_in_group=32)
            sRed[warp, S + 2] = cute.arch.warp_reduction(
                (mm2 * mm2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _fused2_ADD, threads_in_group=32)
            sRed[warp, S + 3] = cute.arch.warp_reduction(
                (mm3 * mm3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _fused2_ADD, threads_in_group=32)
        cute.arch.barrier()
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S]
        io0 = cute.math.rsqrt(cute.arch.warp_reduction(v, _fused2_ADD, threads_in_group=32) / _fused2_D + _fused2_EPS,
                              fastmath=True)
        if cutlass.const_expr(R > 1):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + 1]
            io1 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _fused2_ADD, threads_in_group=32) / _fused2_D + _fused2_EPS,
                fastmath=True,
            )
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + 2]
            io2 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _fused2_ADD, threads_in_group=32) / _fused2_D + _fused2_EPS,
                fastmath=True,
            )
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + 3]
            io3 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _fused2_ADD, threads_in_group=32) / _fused2_D + _fused2_EPS,
                fastmath=True,
            )
            if cutlass.const_expr(S == 4):
                mm1 = mm1.to(BFloat16).to(Float32)
                mm2 = mm2.to(BFloat16).to(Float32)
                mm3 = mm3.to(BFloat16).to(Float32)
        if cutlass.const_expr(S == 4):
            mm0 = mm0.to(BFloat16).to(Float32)

        tO0 = thr.partition_D(cute.local_tile(output_0, tl_shape, (row, 0)))
        frO0 = cute.make_fragment_like(tO0)
        gp0 = cute.make_fragment_like(tSg)
        cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (0, 0))), gp0)
        frO0.store((xc + (mm0 * io0) * gp0.load().to(Float32)).to(BFloat16))
        cute.copy(catom, frO0, tO0)
        if cutlass.const_expr(R > 1):
            tO1 = thr.partition_D(cute.local_tile(output_1, tl_shape, (row, 0)))
            frO1 = cute.make_fragment_like(tO1)
            gp1 = cute.make_fragment_like(tSg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (1, 0))), gp1)
            frO1.store((xc + (mm1 * io1) * gp1.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO1, tO1)
            tO2 = thr.partition_D(cute.local_tile(output_2, tl_shape, (row, 0)))
            frO2 = cute.make_fragment_like(tO2)
            gp2 = cute.make_fragment_like(tSg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (2, 0))), gp2)
            frO2.store((xc + (mm2 * io2) * gp2.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO2, tO2)
            tO3 = thr.partition_D(cute.local_tile(output_3, tl_shape, (row, 0)))
            frO3 = cute.make_fragment_like(tO3)
            gp3 = cute.make_fragment_like(tSg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (3, 0))), gp3)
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
        tl_shape = (1, _fused2_D)
        view32 = cute.make_layout(((32, 1), (8, 4)), stride=((8, 1), (1, 32 * 8)))
        tl_shape32 = (1, 1024)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _fused2_D), stride=(_fused2_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _fused2_D), stride=(_fused2_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _fused2_D), stride=(_fused2_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _fused2_D), stride=(_fused2_D, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _fused2_D), stride=(_fused2_D, 1)))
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
            view32,
            tl_shape32,
        ).launch(grid=[M, 1, 1], block=[threads, 1, 1], smem=smem_bytes, stream=stream)

    return launch


def _fused2_get_fused2(S, R, threads):
    key = ('fused2', S, R, threads)
    if key not in _fused2_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _fused2_make_fused2(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _fused2_COMPILED[key] = cute.compile(
            launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b,
            ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, Int32(1), stream)
    return _fused2_COMPILED[key]


class _fused2_Plan(_cute_Plan):
    def __init__(self, current, history, weights, clock):
        # M > FUSED_MAX_M: base compiles the router+mix route (mix kind measured per case).
        # M <= FUSED_MAX_M: base compiles nothing; _select_fused picks the fused kernel.
        rows = int(current.shape[0])
        super().__init__(current, history, weights, clock,
                         compile_mix=rows > self.fused_max_rows)
        self.fused2 = None
        if self.M <= self.fused_max_rows:
            self._select_fused()

    def _select_fused(self):
        # Measured (probe/batch7): the warp-per-channel router wins only for the wide
        # four-role routers (W >= 12); for W <= 8 and for the single-role finals the
        # verified three-loop router is faster, so keep it there.
        # probe/batch8: at M=512 the warp-per-channel fused kernel is still 15-26 % faster
        # than router+mix for the wide four-role routers (W >= 12), so it covers M <= 512.
        # probe/int_batch1: at M=512 the two-phase kernel at 256 threads reaches 2 CTAs/SM
        # and is 1.18-1.31x faster; M <= 128 keeps the parent kernel.
        if self.M > self.fused_max_rows:
            return
        occ = _fused2_OCC_FUSED2.get((self.S, self.R)) if self.M >= 256 else None
        if occ is not None:
            self.fused2 = _fused2_get_fused2_lean(self.S, self.R, occ)
        elif self.R > 1 and self.W >= 12:
            self.fused2 = _fused2_get_fused2(self.S, self.R, _cute_MIX_THREADS)
        else:
            # narrow routers / finals: base owns the measured OCC_FUSED table
            _cute_Plan._select_fused(self)

    def __call__(self):
        from cuda.bindings.driver import CUstream
        _S, _R, _W, M = self.S, self.R, self.W, self.M
        if self.fused2 is not None:
            bf = BFloat16
            stream = torch.cuda.current_stream().cuda_stream
            self.fused2(self._p(self.hs[0], bf), self._p(self.hs[1], bf),
                        self._p(self.hs[2], bf), self._p(self.hs[3], bf),
                        self._p(self.x, bf), self._p(self.grn, bf), self._p(self.w1, bf),
                        self._p(self.w2flat, bf), self._p(self.stflat, bf),
                        self._p(self.gs, bf), self._p(self.gp, bf),
                        self._p(self.out4[0], bf), self._p(self.out4[1], bf),
                        self._p(self.out4[2], bf), self._p(self.out4[3], bf),
                        Int32(M), CUstream(stream))
            return tuple(o.view_as(self._current) for o in self.out4)
        return _cute_Plan.__call__(self)


_ord9_COMPILED = {}


_ord9_D = _cute_D


_ord9_ADD = _cute_ADD


_ord9_EPS = _cute_EPS


def _ord9_make_fused9_np(S, R, threads=512):
    """One kernel per row; v1 arithmetic, warp-distributed final reductions.

    cache=True keeps W1 (streamed once per CTA) out of L1 and pins the reused gamma/gain rows with evict-last
    (`wiki/techniques/cache-policy.md`). w1_f32=True reads a prepare()-time FP32 copy of router_w1 (BF16->FP32 is exact,
    so the dot is unchanged) instead of converting 8 BF16 per channel per thread.
    """
    vec = 8 if threads <= 512 else 4
    nvec = _ord9_D // (threads * vec)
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
        cute.copy(catom, tX_fr0, fr0)
        x0 = fr0.load().to(Float32)
        sRed[warp, 0] = cute.arch.warp_reduction(
            (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _ord9_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 2):
            tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
            fr1 = cute.make_fragment_like(tX_fr1)
            cute.copy(catom, tX_fr1, fr1)
            x1 = fr1.load().to(Float32)
            sRed[warp, 1] = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _ord9_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 3):
            tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fr2 = cute.make_fragment_like(tX_fr2)
            cute.copy(catom, tX_fr2, fr2)
            x2 = fr2.load().to(Float32)
            sRed[warp, 2] = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _ord9_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 4):
            tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fr3 = cute.make_fragment_like(tX_fr3)
            cute.copy(catom, tX_fr3, fr3)
            x3 = fr3.load().to(Float32)
            sRed[warp, 3] = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _ord9_ADD, threads_in_group=32)
        tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        cute.copy(catom, tX_frc, frc)
        xc = frc.load().to(Float32)
        sRed[warp, S - 1] = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _ord9_ADD, threads_in_group=32)
        cute.arch.barrier()

        # ---- inverses: current redundant (feeds nf without a barrier), history
        #      source i on warp i and published in sInv for the mix.
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S - 1]
        invc = cute.math.rsqrt(cute.arch.warp_reduction(v, _ord9_ADD, threads_in_group=32) / _ord9_D + _ord9_EPS,
                               fastmath=True)
        if cutlass.const_expr(S > 1):
            if warp < S - 1:
                vh = Float32(0.0)
                if lane < warps:
                    vh = sRed[lane, warp]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, _ord9_ADD, threads_in_group=32) / _ord9_D + _ord9_EPS,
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
                _ord9_ADD, threads_in_group=32)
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
                h1 = cute.arch.warp_reduction(v, _ord9_ADD, threads_in_group=32).to(BFloat16).to(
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
                shared_scores[w2] = cute.arch.warp_reduction(hv * wv, _ord9_ADD,
                                                      threads_in_group=32).to(BFloat16).to(
                    Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax: role r on warp r (was: all R roles in every warp)
        if warp < R:
            lmax = shared_scores[warp * S]
            if cutlass.const_expr(S > 1):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 1])
            if cutlass.const_expr(S > 2):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 2])
            if cutlass.const_expr(S > 3):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 3])
            if cutlass.const_expr(S > 4):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 4])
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

        tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom_r, tSg, frg)
        gs = frg.load().to(Float32)
        mm0 = m0 * gs
        sRed[warp, S] = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _ord9_ADD, threads_in_group=32)
        if cutlass.const_expr(R > 1):
            mm1 = m1 * gs
            mm2 = m2 * gs
            mm3 = m3 * gs
            sRed[warp, S + 1] = cute.arch.warp_reduction(
                (mm1 * mm1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _ord9_ADD, threads_in_group=32)
            sRed[warp, S + 2] = cute.arch.warp_reduction(
                (mm2 * mm2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _ord9_ADD, threads_in_group=32)
            sRed[warp, S + 3] = cute.arch.warp_reduction(
                (mm3 * mm3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _ord9_ADD, threads_in_group=32)
        cute.arch.barrier()
        if cutlass.const_expr(R > 2):
            # role r output inverse on warp r, published for the writeback
            if warp < R:
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, S + warp]
                sInv[S + warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _ord9_ADD, threads_in_group=32) / _ord9_D + _ord9_EPS,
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
            io0 = cute.math.rsqrt(cute.arch.warp_reduction(v, _ord9_ADD, threads_in_group=32) / _ord9_D + _ord9_EPS,
                                  fastmath=True)
            io1 = Float32(0.0)
            io2 = Float32(0.0)
            io3 = Float32(0.0)
            if cutlass.const_expr(R > 1):
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, S + 1]
                io1 = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _ord9_ADD, threads_in_group=32) / _ord9_D + _ord9_EPS,
                    fastmath=True)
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
        tl_shape = (1, _ord9_D)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _ord9_D), stride=(_ord9_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _ord9_D), stride=(_ord9_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _ord9_D), stride=(_ord9_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _ord9_D), stride=(_ord9_D, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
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


def _ord9_get_fused9_np(S, R, threads):
    key = ('fused9np', S, R, threads)
    if key not in _ord9_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _ord9_make_fused9_np(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _ord9_COMPILED[key] = cute.compile(
            launch, *([ptr_b] * 15), Int32(1), stream)
    return _ord9_COMPILED[key]


def _ord9_make_fused9_pf(S, R, threads=512):
    """One kernel per row; v1 arithmetic, warp-distributed final reductions.

    cache=True keeps W1 (streamed once per CTA) out of L1 and pins the reused gamma/gain rows with evict-last
    (`wiki/techniques/cache-policy.md`). w1_f32=True reads a prepare()-time FP32 copy of router_w1 (BF16->FP32 is exact,
    so the dot is unchanged) instead of converting 8 BF16 per channel per thread.
    """
    vec = 8 if threads <= 512 else 4
    nvec = _ord9_D // (threads * vec)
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
            _ord9_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 2):
            tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
            fr1 = cute.make_fragment_like(tX_fr1)
            cute.copy(catom, tX_fr1, fr1)
            x1 = fr1.load().to(Float32)
            sRed[warp, 1] = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _ord9_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 3):
            tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fr2 = cute.make_fragment_like(tX_fr2)
            cute.copy(catom, tX_fr2, fr2)
            x2 = fr2.load().to(Float32)
            sRed[warp, 2] = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _ord9_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 4):
            tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fr3 = cute.make_fragment_like(tX_fr3)
            cute.copy(catom, tX_fr3, fr3)
            x3 = fr3.load().to(Float32)
            sRed[warp, 3] = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _ord9_ADD, threads_in_group=32)
        tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        cute.copy(catom, tX_frc, frc)
        xc = frc.load().to(Float32)
        sRed[warp, S - 1] = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _ord9_ADD, threads_in_group=32)
        cute.arch.barrier()

        # ---- inverses: current redundant (feeds nf without a barrier), history
        #      source i on warp i and published in sInv for the mix.
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S - 1]
        invc = cute.math.rsqrt(cute.arch.warp_reduction(v, _ord9_ADD, threads_in_group=32) / _ord9_D + _ord9_EPS,
                               fastmath=True)
        if cutlass.const_expr(S > 1):
            if warp < S - 1:
                vh = Float32(0.0)
                if lane < warps:
                    vh = sRed[lane, warp]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, _ord9_ADD, threads_in_group=32) / _ord9_D + _ord9_EPS,
                    fastmath=True)

        # ---- router: BF16(x*inv*gamma) then column-parallel W1 dots (v1 body)
        nf = (xc * invc * frgr.load().to(Float32)).to(BFloat16).to(Float32)
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom_w1, tSw, frw)
            sRed[warp, nr + w] = cute.arch.warp_reduction(
                (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                                     reduction_profile=0),
                _ord9_ADD, threads_in_group=32)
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
                h1 = cute.arch.warp_reduction(v, _ord9_ADD, threads_in_group=32).to(BFloat16).to(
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
                shared_scores[w2] = cute.arch.warp_reduction(hv * wv, _ord9_ADD,
                                                      threads_in_group=32).to(BFloat16).to(
                    Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax: role r on warp r (was: all R roles in every warp)
        if warp < R:
            lmax = shared_scores[warp * S]
            if cutlass.const_expr(S > 1):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 1])
            if cutlass.const_expr(S > 2):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 2])
            if cutlass.const_expr(S > 3):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 3])
            if cutlass.const_expr(S > 4):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 4])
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

        gs = frg.load().to(Float32)
        mm0 = m0 * gs
        sRed[warp, S] = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _ord9_ADD, threads_in_group=32)
        if cutlass.const_expr(R > 1):
            mm1 = m1 * gs
            mm2 = m2 * gs
            mm3 = m3 * gs
            sRed[warp, S + 1] = cute.arch.warp_reduction(
                (mm1 * mm1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _ord9_ADD, threads_in_group=32)
            sRed[warp, S + 2] = cute.arch.warp_reduction(
                (mm2 * mm2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _ord9_ADD, threads_in_group=32)
            sRed[warp, S + 3] = cute.arch.warp_reduction(
                (mm3 * mm3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _ord9_ADD, threads_in_group=32)
        cute.arch.barrier()
        if cutlass.const_expr(R > 2):
            # role r output inverse on warp r, published for the writeback
            if warp < R:
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, S + warp]
                sInv[S + warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _ord9_ADD, threads_in_group=32) / _ord9_D + _ord9_EPS,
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
            io0 = cute.math.rsqrt(cute.arch.warp_reduction(v, _ord9_ADD, threads_in_group=32) / _ord9_D + _ord9_EPS,
                                  fastmath=True)
            io1 = Float32(0.0)
            io2 = Float32(0.0)
            io3 = Float32(0.0)
            if cutlass.const_expr(R > 1):
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, S + 1]
                io1 = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _ord9_ADD, threads_in_group=32) / _ord9_D + _ord9_EPS,
                    fastmath=True)
        if cutlass.const_expr(S == 4):
            mm0 = mm0.to(BFloat16).to(Float32)
            if cutlass.const_expr(R > 1):
                mm1 = mm1.to(BFloat16).to(Float32)
                mm2 = mm2.to(BFloat16).to(Float32)
                mm3 = mm3.to(BFloat16).to(Float32)

        tO0 = thr.partition_D(cute.local_tile(output_0, tl_shape, (row, 0)))
        frO0 = cute.make_fragment_like(tO0)
        frO0.store((xc + (mm0 * io0) * gp0.load().to(Float32)).to(BFloat16))
        cute.copy(catom, frO0, tO0)
        if cutlass.const_expr(R > 1):
            tO1 = thr.partition_D(cute.local_tile(output_1, tl_shape, (row, 0)))
            frO1 = cute.make_fragment_like(tO1)
            frO1.store((xc + (mm1 * io1) * gp1.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO1, tO1)
            tO2 = thr.partition_D(cute.local_tile(output_2, tl_shape, (row, 0)))
            frO2 = cute.make_fragment_like(tO2)
            frO2.store((xc + (mm2 * io2) * gp2.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO2, tO2)
            tO3 = thr.partition_D(cute.local_tile(output_3, tl_shape, (row, 0)))
            frO3 = cute.make_fragment_like(tO3)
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
        tl_shape = (1, _ord9_D)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _ord9_D), stride=(_ord9_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _ord9_D), stride=(_ord9_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _ord9_D), stride=(_ord9_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _ord9_D), stride=(_ord9_D, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _ord9_D), stride=(_ord9_D, 1)))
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


def _ord9_get_fused9_pf(S, R, threads):
    key = ('fused9pf', S, R, threads)
    if key not in _ord9_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _ord9_make_fused9_pf(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _ord9_COMPILED[key] = cute.compile(
            launch, *([ptr_b] * 15), Int32(1), stream)
    return _ord9_COMPILED[key]


class _ord9_Plan(_fused2_Plan):
    def __init__(self, current, history, weights, clock):
        # _select_fused runs inside parent.__init__, so set the switches first.
        self.fused3 = None
        self.max_m = int('512')
        self.threads = int(str(_cute_MIX_THREADS))
        super().__init__(current, history, weights, clock)

    def _select_fused(self):
        if self.M <= min(self.max_m, self.fused_max_rows):
            if self.M > 128:
                # M=512 row (measured, probe/ord3_batch10.log): the no-prefetch kernel at
                # 256 threads puts S=3 at REG:128 (2 CTAs/SM) -> 1.55x; S>=4 stays at 512
                # threads -> 1.20-1.24x; the finals are 1.10x / 1.21x at 512 threads.
                th = 256 if (self.S == 3 and self.R > 1) else 512
                self.fused3 = _ord9_get_fused9_np(self.S, self.R, th)
            elif self.R == 1:
                # Static-stream prefetch is a win for the four-role kernels (+3.8..10.5 %)
                # but costs ~8 % on the S=5 final, where it delays the five source loads to
                # save one 16 B post-gain load (probe/ord3_batch9.log).
                self.fused3 = _ord9_get_fused9_np(self.S, self.R, self.threads)
            else:
                self.fused3 = _ord9_get_fused9_pf(self.S, self.R, self.threads)
        else:
            _fused2_Plan._select_fused(self)

    def __call__(self):
        from cuda.bindings.driver import CUstream
        if self.fused3 is not None:
            bf = BFloat16
            stream = torch.cuda.current_stream().cuda_stream
            self.fused3(self._p(self.hs[0], bf), self._p(self.hs[1], bf),
                        self._p(self.hs[2], bf), self._p(self.hs[3], bf),
                        self._p(self.x, bf), self._p(self.grn, bf), self._p(self.w1, bf),
                        self._p(self.w2flat, bf), self._p(self.stflat, bf),
                        self._p(self.gs, bf), self._p(self.gp, bf),
                        self._p(self.out4[0], bf), self._p(self.out4[1], bf),
                        self._p(self.out4[2], bf), self._p(self.out4[3], bf),
                        Int32(self.M), CUstream(stream))
            return tuple(o.view_as(self._current) for o in self.out4)
        return super().__call__()


_broad4_final_PRED_SMALL = {(2, 4), (3, 4), (5, 4)}


_pred4n_COMPILED = {}


_pred4n_D = _cute_D


_pred4n_PRED = 8   # group partials per warp (GROUP=4)


_pred4n_ADD = _cute_ADD


_pred4n_EPS = _cute_EPS


def _pred4n_make_fused9_pred_pf(S, R, threads=512):
    """One kernel per row; v1 arithmetic, warp-distributed final reductions.

    cache=True keeps W1 (streamed once per CTA) out of L1 and pins the reused gamma/gain rows with evict-last
    (`wiki/techniques/cache-policy.md`). w1_f32=True reads a prepare()-time FP32 copy of router_w1 (BF16->FP32 is exact,
    so the dot is unchanged) instead of converting 8 BF16 per channel per thread.
    """
    vec = 8 if threads <= 512 else 4
    nvec = _pred4n_D // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + R
    slots = nr + W
    rounds = (W + warps - 1) // warps
    # The smem allocator rounds every buffer up to 16 B; pad the inverse slot array
    # to a 16 B multiple and keep 256 B of headroom so the launch never under-requests.
    inv_slots = ((S + R + 1 + 3) // 4) * 4
    smem_bytes = warps * _pred4n_PRED * slots * 4 + (3 * W + W * W) * 4 + inv_slots * 4 + 256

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
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _pred4n_PRED)), byte_alignment=4)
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
            _pred4n_ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 2):
            tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
            fr1 = cute.make_fragment_like(tX_fr1)
            cute.copy(catom, tX_fr1, fr1)
            x1 = fr1.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[1, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 3):
            tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fr2 = cute.make_fragment_like(tX_fr2)
            cute.copy(catom, tX_fr2, fr2)
            x2 = fr2.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[2, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 4):
            tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fr3 = cute.make_fragment_like(tX_fr3)
            cute.copy(catom, tX_fr3, fr3)
            x3 = fr3.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[3, warp * 8 + lane // 4] = pval
        tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        cute.copy(catom, tX_frc, frc)
        xc = frc.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _pred4n_ADD, threads_in_group=4)
        sRed[S - 1, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- inverses: current redundant (feeds nf without a barrier), history
        #      source i on warp i and published in sInv for the mix.
        v = Float32(0.0)
        for _q6 in range(warps * _pred4n_PRED // 32):
            v = v + sRed[S - 1, lane + _q6 * 32]
        invc = cute.math.rsqrt(cute.arch.warp_reduction(v, _pred4n_ADD, threads_in_group=32) / _pred4n_D + _pred4n_EPS,
                               fastmath=True)
        if cutlass.const_expr(S > 1):
            if warp < S - 1:
                vh = Float32(0.0)
                for _q7 in range(warps * _pred4n_PRED // 32):
                    vh = vh + sRed[warp, lane + _q7 * 32]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, _pred4n_ADD, threads_in_group=32) / _pred4n_D + _pred4n_EPS,
                    fastmath=True)

        # ---- router: BF16(x*inv*gamma) then column-parallel W1 dots (v1 body)
        nf = (xc * invc * frgr.load().to(Float32)).to(BFloat16).to(Float32)
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom_w1, tSw, frw)
            pval = cute.arch.warp_reduction(
                (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                                     reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[nr + w, warp * 8 + lane // 4] = pval
        if tidx < W * W:
            sW2[tidx] = router_w2[tidx].to(Float32)
        cute.arch.barrier()

        # ---- channel w finished by warp w (was: all W serially in every warp)
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                v = Float32(0.0)
                for _q8 in range(warps * _pred4n_PRED // 32):
                    v = v + sRed[nr + w, lane + _q8 * 32]
                h1 = cute.arch.warp_reduction(v, _pred4n_ADD, threads_in_group=32).to(BFloat16).to(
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
                shared_scores[w2] = cute.arch.warp_reduction(hv * wv, _pred4n_ADD,
                                                      threads_in_group=32).to(BFloat16).to(
                    Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax: role r on warp r (was: all R roles in every warp)
        if warp < R:
            lmax = shared_scores[warp * S]
            if cutlass.const_expr(S > 1):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 1])
            if cutlass.const_expr(S > 2):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 2])
            if cutlass.const_expr(S > 3):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 3])
            if cutlass.const_expr(S > 4):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 4])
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

        gs = frg.load().to(Float32)
        mm0 = m0 * gs
        pval = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _pred4n_ADD, threads_in_group=4)
        sRed[S, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(R > 1):
            mm1 = m1 * gs
            mm2 = m2 * gs
            mm3 = m3 * gs
            pval = cute.arch.warp_reduction(
                (mm1 * mm1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[S + 1, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (mm2 * mm2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[S + 2, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (mm3 * mm3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[S + 3, warp * 8 + lane // 4] = pval
        cute.arch.barrier()
        if cutlass.const_expr(R > 2):
            # role r output inverse on warp r, published for the writeback
            if warp < R:
                v = Float32(0.0)
                for _q9 in range(warps * _pred4n_PRED // 32):
                    v = v + sRed[S + warp, lane + _q9 * 32]
                sInv[S + warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _pred4n_ADD, threads_in_group=32) / _pred4n_D + _pred4n_EPS,
                    fastmath=True)
            cute.arch.barrier()
            io0 = sInv[S]
            io1 = sInv[S + 1]
            io2 = sInv[S + 2]
            io3 = sInv[S + 3]
        else:
            v = Float32(0.0)
            for _q10 in range(warps * _pred4n_PRED // 32):
                v = v + sRed[S, lane + _q10 * 32]
            io0 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _pred4n_ADD, threads_in_group=32) / _pred4n_D + _pred4n_EPS,
                fastmath=True,
            )
            io1 = Float32(0.0)
            io2 = Float32(0.0)
            io3 = Float32(0.0)
            if cutlass.const_expr(R > 1):
                v = Float32(0.0)
                for _q11 in range(warps * _pred4n_PRED // 32):
                    v = v + sRed[S + 1, lane + _q11 * 32]
                io1 = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _pred4n_ADD, threads_in_group=32) / _pred4n_D + _pred4n_EPS,
                    fastmath=True)
        if cutlass.const_expr(S == 4):
            mm0 = mm0.to(BFloat16).to(Float32)
            if cutlass.const_expr(R > 1):
                mm1 = mm1.to(BFloat16).to(Float32)
                mm2 = mm2.to(BFloat16).to(Float32)
                mm3 = mm3.to(BFloat16).to(Float32)

        tO0 = thr.partition_D(cute.local_tile(output_0, tl_shape, (row, 0)))
        frO0 = cute.make_fragment_like(tO0)
        frO0.store((xc + (mm0 * io0) * gp0.load().to(Float32)).to(BFloat16))
        cute.copy(catom, frO0, tO0)
        if cutlass.const_expr(R > 1):
            tO1 = thr.partition_D(cute.local_tile(output_1, tl_shape, (row, 0)))
            frO1 = cute.make_fragment_like(tO1)
            frO1.store((xc + (mm1 * io1) * gp1.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO1, tO1)
            tO2 = thr.partition_D(cute.local_tile(output_2, tl_shape, (row, 0)))
            frO2 = cute.make_fragment_like(tO2)
            frO2.store((xc + (mm2 * io2) * gp2.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO2, tO2)
            tO3 = thr.partition_D(cute.local_tile(output_3, tl_shape, (row, 0)))
            frO3 = cute.make_fragment_like(tO3)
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
        tl_shape = (1, _pred4n_D)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _pred4n_D), stride=(_pred4n_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _pred4n_D), stride=(_pred4n_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _pred4n_D), stride=(_pred4n_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _pred4n_D), stride=(_pred4n_D, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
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


def _pred4n_get_fused9_pred_pf(S, R, threads):
    key = ('fused9pred_pf', S, R, threads)
    if key not in _pred4n_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _pred4n_make_fused9_pred_pf(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _pred4n_COMPILED[key] = cute.compile(
            launch, *([ptr_b] * 15), Int32(1), stream)
    return _pred4n_COMPILED[key]


_broad4_final_PRED_M512 = {(5, 4), (5, 1)}


def _pred4n_make_fused9_pred_np(S, R, threads=512):
    """One kernel per row; v1 arithmetic, warp-distributed final reductions.

    cache=True keeps W1 (streamed once per CTA) out of L1 and pins the reused gamma/gain rows with evict-last
    (`wiki/techniques/cache-policy.md`). w1_f32=True reads a prepare()-time FP32 copy of router_w1 (BF16->FP32 is exact,
    so the dot is unchanged) instead of converting 8 BF16 per channel per thread.
    """
    vec = 8 if threads <= 512 else 4
    nvec = _pred4n_D // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + R
    slots = nr + W
    rounds = (W + warps - 1) // warps
    # The smem allocator rounds every buffer up to 16 B; pad the inverse slot array
    # to a 16 B multiple and keep 256 B of headroom so the launch never under-requests.
    inv_slots = ((S + R + 1 + 3) // 4) * 4
    smem_bytes = warps * _pred4n_PRED * slots * 4 + (3 * W + W * W) * 4 + inv_slots * 4 + 256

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
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _pred4n_PRED)), byte_alignment=4)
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
            _pred4n_ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 2):
            tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
            fr1 = cute.make_fragment_like(tX_fr1)
            cute.copy(catom, tX_fr1, fr1)
            x1 = fr1.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[1, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 3):
            tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fr2 = cute.make_fragment_like(tX_fr2)
            cute.copy(catom, tX_fr2, fr2)
            x2 = fr2.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[2, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 4):
            tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fr3 = cute.make_fragment_like(tX_fr3)
            cute.copy(catom, tX_fr3, fr3)
            x3 = fr3.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[3, warp * 8 + lane // 4] = pval
        tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        cute.copy(catom, tX_frc, frc)
        xc = frc.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _pred4n_ADD, threads_in_group=4)
        sRed[S - 1, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- inverses: current redundant (feeds nf without a barrier), history
        #      source i on warp i and published in sInv for the mix.
        v = Float32(0.0)
        for _q0 in range(warps * _pred4n_PRED // 32):
            v = v + sRed[S - 1, lane + _q0 * 32]
        invc = cute.math.rsqrt(cute.arch.warp_reduction(v, _pred4n_ADD, threads_in_group=32) / _pred4n_D + _pred4n_EPS,
                               fastmath=True)
        if cutlass.const_expr(S > 1):
            if warp < S - 1:
                vh = Float32(0.0)
                for _q1 in range(warps * _pred4n_PRED // 32):
                    vh = vh + sRed[warp, lane + _q1 * 32]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, _pred4n_ADD, threads_in_group=32) / _pred4n_D + _pred4n_EPS,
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
            pval = cute.arch.warp_reduction(
                (nf * frw.load().to(Float32)).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                                     reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[nr + w, warp * 8 + lane // 4] = pval
        if tidx < W * W:
            sW2[tidx] = router_w2[tidx].to(Float32)
        cute.arch.barrier()

        # ---- channel w finished by warp w (was: all W serially in every warp)
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                v = Float32(0.0)
                for _q2 in range(warps * _pred4n_PRED // 32):
                    v = v + sRed[nr + w, lane + _q2 * 32]
                h1 = cute.arch.warp_reduction(v, _pred4n_ADD, threads_in_group=32).to(BFloat16).to(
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
                shared_scores[w2] = cute.arch.warp_reduction(hv * wv, _pred4n_ADD,
                                                      threads_in_group=32).to(BFloat16).to(
                    Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax: role r on warp r (was: all R roles in every warp)
        if warp < R:
            lmax = shared_scores[warp * S]
            if cutlass.const_expr(S > 1):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 1])
            if cutlass.const_expr(S > 2):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 2])
            if cutlass.const_expr(S > 3):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 3])
            if cutlass.const_expr(S > 4):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 4])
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

        tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom_r, tSg, frg)
        gs = frg.load().to(Float32)
        mm0 = m0 * gs
        pval = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _pred4n_ADD, threads_in_group=4)
        sRed[S, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(R > 1):
            mm1 = m1 * gs
            mm2 = m2 * gs
            mm3 = m3 * gs
            pval = cute.arch.warp_reduction(
                (mm1 * mm1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[S + 1, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (mm2 * mm2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[S + 2, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (mm3 * mm3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                _pred4n_ADD, threads_in_group=4)
            sRed[S + 3, warp * 8 + lane // 4] = pval
        cute.arch.barrier()
        if cutlass.const_expr(R > 2):
            # role r output inverse on warp r, published for the writeback
            if warp < R:
                v = Float32(0.0)
                for _q3 in range(warps * _pred4n_PRED // 32):
                    v = v + sRed[S + warp, lane + _q3 * 32]
                sInv[S + warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _pred4n_ADD, threads_in_group=32) / _pred4n_D + _pred4n_EPS,
                    fastmath=True)
            cute.arch.barrier()
            io0 = sInv[S]
            io1 = sInv[S + 1]
            io2 = sInv[S + 2]
            io3 = sInv[S + 3]
        else:
            v = Float32(0.0)
            for _q4 in range(warps * _pred4n_PRED // 32):
                v = v + sRed[S, lane + _q4 * 32]
            io0 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _pred4n_ADD, threads_in_group=32) / _pred4n_D + _pred4n_EPS,
                fastmath=True,
            )
            io1 = Float32(0.0)
            io2 = Float32(0.0)
            io3 = Float32(0.0)
            if cutlass.const_expr(R > 1):
                v = Float32(0.0)
                for _q5 in range(warps * _pred4n_PRED // 32):
                    v = v + sRed[S + 1, lane + _q5 * 32]
                io1 = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _pred4n_ADD, threads_in_group=32) / _pred4n_D + _pred4n_EPS,
                    fastmath=True)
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
        tl_shape = (1, _pred4n_D)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _pred4n_D), stride=(_pred4n_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _pred4n_D), stride=(_pred4n_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _pred4n_D), stride=(_pred4n_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _pred4n_D), stride=(_pred4n_D, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _pred4n_D), stride=(_pred4n_D, 1)))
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


def _pred4n_get_fused9_pred_np(S, R, threads):
    key = ('fused9pred_np', S, R, threads)
    if key not in _pred4n_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _pred4n_make_fused9_pred_np(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _pred4n_COMPILED[key] = cute.compile(
            launch, *([ptr_b] * 15), Int32(1), stream)
    return _pred4n_COMPILED[key]


_broad4_final_WIN_M512 = {(4, 4)}


_winner_COMPILED = {}


_winner_D = _cute_D


_winner_ADD = _cute_ADD


_winner_EPS = _cute_EPS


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
                             reduction_profile=0), _winner_ADD, threads_in_group=32)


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
    nvec = _winner_D // (threads * vec)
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
            _winner_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 2):
            tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
            fr1 = cute.make_fragment_like(tX_fr1)
            xfl.append(fr1)
            cute.copy(catom, tX_fr1, fr1)
            x1 = fr1.load().to(Float32)
            sRed[warp, 1] = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _winner_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 3):
            tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fr2 = cute.make_fragment_like(tX_fr2)
            xfl.append(fr2)
            cute.copy(catom, tX_fr2, fr2)
            x2 = fr2.load().to(Float32)
            sRed[warp, 2] = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _winner_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 4):
            tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fr3 = cute.make_fragment_like(tX_fr3)
            xfl.append(fr3)
            cute.copy(catom, tX_fr3, fr3)
            x3 = fr3.load().to(Float32)
            sRed[warp, 3] = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _winner_ADD, threads_in_group=32)
        tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        cute.copy(catom, tX_frc, frc)
        xc = frc.load().to(Float32)
        sRed[warp, S - 1] = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _winner_ADD, threads_in_group=32)
        cute.arch.barrier()

        # ---- inverses: current redundant (feeds nf without a barrier), history
        #      source i on warp i and published in sInv for the mix.
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S - 1]
        invc = cute.math.rsqrt(cute.arch.warp_reduction(v, _winner_ADD, threads_in_group=32) / _winner_D + _winner_EPS,
                               fastmath=True)
        if cutlass.const_expr(S > 1):
            if warp < S - 1:
                vh = Float32(0.0)
                if lane < warps:
                    vh = sRed[lane, warp]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, _winner_ADD, threads_in_group=32) / _winner_D + _winner_EPS,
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
                _winner_ADD, threads_in_group=32)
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
                h1 = cute.arch.warp_reduction(v, _winner_ADD, threads_in_group=32).to(BFloat16).to(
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
                shared_scores[w2] = cute.arch.warp_reduction(hv * wv, _winner_ADD,
                                                      threads_in_group=32).to(BFloat16).to(
                    Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax: role r on warp r (was: all R roles in every warp)
        if warp < R:
            lmax = shared_scores[warp * S]
            if cutlass.const_expr(S > 1):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 1])
            if cutlass.const_expr(S > 2):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 2])
            if cutlass.const_expr(S > 3):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 3])
            if cutlass.const_expr(S > 4):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 4])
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
                    cute.arch.warp_reduction(v, _winner_ADD, threads_in_group=32) / _winner_D + _winner_EPS,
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
                cute.arch.warp_reduction(v, _winner_ADD, threads_in_group=32) / _winner_D + _winner_EPS,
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
                    cute.arch.warp_reduction(v, _winner_ADD, threads_in_group=32) / _winner_D + _winner_EPS,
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
        tl_shape = (1, _winner_D)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _winner_D), stride=(_winner_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _winner_D), stride=(_winner_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _winner_D), stride=(_winner_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _winner_D), stride=(_winner_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _winner_D), stride=(_winner_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _winner_D), stride=(_winner_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _winner_D), stride=(_winner_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _winner_D), stride=(_winner_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _winner_D), stride=(_winner_D, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _winner_D), stride=(_winner_D, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _winner_D), stride=(_winner_D, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _winner_D), stride=(_winner_D, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _winner_D), stride=(_winner_D, 1)))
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


class _broad4_final_Plan(_ord9_Plan):
    def _select_fused(self):
        M, S, R = self.M, self.S, self.R
        if M <= 128 and (S, R) in _broad4_final_PRED_SMALL:
            self.fused3 = _pred4n_get_fused9_pred_pf(S, R, 512)
        elif 128 < M <= 512 and (S, R) in _broad4_final_PRED_M512:
            self.fused3 = _pred4n_get_fused9_pred_np(S, R, 512)
        elif 128 < M <= 512 and (S, R) in _broad4_final_WIN_M512:
            self.fused3 = _winner_get_fused9_win_np(S, R, 256)
        else:
            _ord9_Plan._select_fused(self)


_broad5_R5_BM = 2


_broad5_R5_THREADS = 256


_lg4_MIX_V2 = {(2, 4), (3, 4), (4, 4), (5, 4)}


_lg4_MIX_V2 -= set(tuple(int(x) for x in t.split('R')) for t in
               ''.split(',') if t)


_lg4_COMPILED = {}


_lg4_D = _cute_D


_lg4_ADD = _cute_ADD


_lg4_EPS = _cute_EPS


def _lg4_make_mix_v2(S, R, threads=512):
    """State-F ``_make_mix`` with warp-distributed final reductions."""
    vec = 8
    nvec = _lg4_D // (threads * vec)
    warps = threads // 32
    slots = S + R
    inv_slots = ((slots + 3) // 4) * 4
    # The smem allocator rounds every buffer up to 16 B; keep headroom so the
    # launch never under-requests (notes/iter3-ordinary.md section 2).
    smem_bytes = S * _lg4_D * 2 + warps * slots * 4 + inv_slots * 4 + 256

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mSc: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_0: cute.Tensor, output_1: cute.Tensor, output_2: cute.Tensor, output_3: cute.Tensor,
               view: cute.Layout, tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((warps, slots)), byte_alignment=4)
        sInv = smem.allocate_tensor(Float32, cute.make_layout((inv_slots,)), byte_alignment=4)
        sX0 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _lg4_D), order=(1, 0)),
                                   byte_alignment=16)
        sXc = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _lg4_D), order=(1, 0)),
                                   byte_alignment=16)
        if cutlass.const_expr(S > 2):
            sX1 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _lg4_D), order=(1, 0)),
                                       byte_alignment=16)
        if cutlass.const_expr(S > 3):
            sX2 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _lg4_D), order=(1, 0)),
                                       byte_alignment=16)
        if cutlass.const_expr(S > 4):
            sX3 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, _lg4_D), order=(1, 0)),
                                       byte_alignment=16)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=128)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        thra = tiled_a.get_slice(tidx)

        # ---- stage A: stage every source row in shared with async copies, then row sumsq
        cute.copy(gasync, thra.partition_S(cute.local_tile(history_0, tl_shape, (row, 0))),
                  thra.partition_D(sX0))
        if cutlass.const_expr(S > 2):
            cute.copy(gasync, thra.partition_S(cute.local_tile(history_1, tl_shape, (row, 0))),
                      thra.partition_D(sX1))
        if cutlass.const_expr(S > 3):
            cute.copy(gasync, thra.partition_S(cute.local_tile(history_2, tl_shape, (row, 0))),
                      thra.partition_D(sX2))
        if cutlass.const_expr(S > 4):
            cute.copy(gasync, thra.partition_S(cute.local_tile(history_3, tl_shape, (row, 0))),
                      thra.partition_D(sX3))
        cute.copy(gasync, thra.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0))),
                  thra.partition_D(sXc))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        fr0 = cute.make_fragment_like(thr.partition_S(sX0))
        cute.copy(catom, thr.partition_S(sX0), fr0)
        x0 = fr0.load().to(Float32)
        sRed[warp, 0] = cute.arch.warp_reduction(
            (x0 * x0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _lg4_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 2):
            fr1 = cute.make_fragment_like(thr.partition_S(sX1))
            cute.copy(catom, thr.partition_S(sX1), fr1)
            x1 = fr1.load().to(Float32)
            sRed[warp, 1] = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _lg4_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 3):
            fr2 = cute.make_fragment_like(thr.partition_S(sX2))
            cute.copy(catom, thr.partition_S(sX2), fr2)
            x2 = fr2.load().to(Float32)
            sRed[warp, 2] = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _lg4_ADD, threads_in_group=32)
        if cutlass.const_expr(S > 4):
            fr3 = cute.make_fragment_like(thr.partition_S(sX3))
            cute.copy(catom, thr.partition_S(sX3), fr3)
            x3 = fr3.load().to(Float32)
            sRed[warp, 3] = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _lg4_ADD, threads_in_group=32)
        frc = cute.make_fragment_like(thr.partition_S(sXc))
        cute.copy(catom, thr.partition_S(sXc), frc)
        xc = frc.load().to(Float32)
        sRed[warp, S - 1] = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _lg4_ADD, threads_in_group=32)
        cute.arch.barrier()
        # warp i finishes source i's inverse, one broadcast instead of S
        # redundant cross-warp reductions in every warp.
        if warp < S:
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, warp]
            r = cute.math.rsqrt(cute.arch.warp_reduction(v, _lg4_ADD, threads_in_group=32) / _lg4_D + _lg4_EPS,
                                fastmath=True)
            if lane == 0:
                sInv[warp] = r
        cute.arch.barrier()
        inv0 = sInv[0]
        inv1 = Float32(0.0)
        inv2 = Float32(0.0)
        inv3 = Float32(0.0)
        if cutlass.const_expr(S > 2):
            inv1 = sInv[1]
        if cutlass.const_expr(S > 3):
            inv2 = sInv[2]
        if cutlass.const_expr(S > 4):
            inv3 = sInv[3]
        invc = sInv[S - 1]

        # ---- stage B: mixed accumulators straight from shared
        m0 = x0 * (mSc[row, 0].to(Float32) * inv0)
        m1 = Float32(0.0)
        m2 = Float32(0.0)
        m3 = Float32(0.0)
        if cutlass.const_expr(R > 1):
            m1 = x0 * (mSc[row, S].to(Float32) * inv0)
            m2 = x0 * (mSc[row, 2 * S].to(Float32) * inv0)
            m3 = x0 * (mSc[row, 3 * S].to(Float32) * inv0)
        if cutlass.const_expr(S > 2):
            m0 = m0 + x1 * (mSc[row, 1].to(Float32) * inv1)
            if cutlass.const_expr(R > 1):
                m1 = m1 + x1 * (mSc[row, S + 1].to(Float32) * inv1)
                m2 = m2 + x1 * (mSc[row, 2 * S + 1].to(Float32) * inv1)
                m3 = m3 + x1 * (mSc[row, 3 * S + 1].to(Float32) * inv1)
        if cutlass.const_expr(S > 3):
            m0 = m0 + x2 * (mSc[row, 2].to(Float32) * inv2)
            if cutlass.const_expr(R > 1):
                m1 = m1 + x2 * (mSc[row, S + 2].to(Float32) * inv2)
                m2 = m2 + x2 * (mSc[row, 2 * S + 2].to(Float32) * inv2)
                m3 = m3 + x2 * (mSc[row, 3 * S + 2].to(Float32) * inv2)
        if cutlass.const_expr(S > 4):
            m0 = m0 + x3 * (mSc[row, 3].to(Float32) * inv3)
            if cutlass.const_expr(R > 1):
                m1 = m1 + x3 * (mSc[row, S + 3].to(Float32) * inv3)
                m2 = m2 + x3 * (mSc[row, 2 * S + 3].to(Float32) * inv3)
                m3 = m3 + x3 * (mSc[row, 3 * S + 3].to(Float32) * inv3)
        m0 = m0 + xc * (mSc[row, S - 1].to(Float32) * invc)
        if cutlass.const_expr(R > 1):
            m1 = m1 + xc * (mSc[row, 2 * S - 1].to(Float32) * invc)
            m2 = m2 + xc * (mSc[row, 3 * S - 1].to(Float32) * invc)
            m3 = m3 + xc * (mSc[row, 4 * S - 1].to(Float32) * invc)

        tSg = thr.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom, tSg, frg)
        gs = frg.load().to(Float32)
        mm0 = m0 * gs
        sRed[warp, S] = cute.arch.warp_reduction(
            (mm0 * mm0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _lg4_ADD, threads_in_group=32)
        if cutlass.const_expr(R > 1):
            mm1 = m1 * gs
            mm2 = m2 * gs
            mm3 = m3 * gs
            sRed[warp, S + 1] = cute.arch.warp_reduction(
                (mm1 * mm1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _lg4_ADD, threads_in_group=32)
            sRed[warp, S + 2] = cute.arch.warp_reduction(
                (mm2 * mm2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _lg4_ADD, threads_in_group=32)
            sRed[warp, S + 3] = cute.arch.warp_reduction(
                (mm3 * mm3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0), _lg4_ADD, threads_in_group=32)
        cute.arch.barrier()
        # warp r finishes role r's output inverse.
        if warp < R:
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + warp]
            r = cute.math.rsqrt(cute.arch.warp_reduction(v, _lg4_ADD, threads_in_group=32) / _lg4_D + _lg4_EPS,
                                fastmath=True)
            if lane == 0:
                sInv[S + warp] = r
        cute.arch.barrier()
        io0 = sInv[S]
        io1 = Float32(0.0)
        io2 = Float32(0.0)
        io3 = Float32(0.0)
        if cutlass.const_expr(R > 1):
            io1 = sInv[S + 1]
            io2 = sInv[S + 2]
            io3 = sInv[S + 3]
        if cutlass.const_expr(S == 4):
            mm0 = mm0.to(BFloat16).to(Float32)
            if cutlass.const_expr(R > 1):
                mm1 = mm1.to(BFloat16).to(Float32)
                mm2 = mm2.to(BFloat16).to(Float32)
                mm3 = mm3.to(BFloat16).to(Float32)

        # ---- stage C: current + (mixed * inv_out) * post gain
        tO0 = thr.partition_D(cute.local_tile(output_0, tl_shape, (row, 0)))
        frO0 = cute.make_fragment_like(tO0)
        gp0 = cute.make_fragment_like(tSg)
        cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (0, 0))), gp0)
        frO0.store((xc + (mm0 * io0) * gp0.load().to(Float32)).to(BFloat16))
        cute.copy(catom, frO0, tO0)
        if cutlass.const_expr(R > 1):
            tO1 = thr.partition_D(cute.local_tile(output_1, tl_shape, (row, 0)))
            frO1 = cute.make_fragment_like(tO1)
            gp1 = cute.make_fragment_like(tSg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (1, 0))), gp1)
            frO1.store((xc + (mm1 * io1) * gp1.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO1, tO1)
            tO2 = thr.partition_D(cute.local_tile(output_2, tl_shape, (row, 0)))
            frO2 = cute.make_fragment_like(tO2)
            gp2 = cute.make_fragment_like(tSg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (2, 0))), gp2)
            frO2.store((xc + (mm2 * io2) * gp2.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO2, tO2)
            tO3 = thr.partition_D(cute.local_tile(output_3, tl_shape, (row, 0)))
            frO3 = cute.make_fragment_like(tO3)
            gp3 = cute.make_fragment_like(tSg)
            cute.copy(catom, thr.partition_S(cute.local_tile(post_gain, tl_shape, (3, 0))), gp3)
            frO3.store((xc + (mm3 * io3) * gp3.load().to(Float32)).to(BFloat16))
            cute.copy(catom, frO3, tO3)

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, scp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               o0p: cute.Pointer, o1p: cute.Pointer, o2p: cute.Pointer, o3p: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _lg4_D)
        W = S * R
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        mSc = cute.make_tensor(scp, cute.make_layout((M, W), stride=(W, 1)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _lg4_D), stride=(_lg4_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _lg4_D), stride=(_lg4_D, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        kernel(
            history_0,
            history_1,
            history_2,
            history_3,
            current_tensor,
            mSc,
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


def _lg4_get_mix_v2(S, R, threads):
    key = ('v2', S, R, threads)
    if key not in _lg4_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _lg4_make_mix_v2(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _lg4_COMPILED[key] = cute.compile(
            launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f, ptr_b, ptr_b,
            ptr_b, ptr_b, ptr_b, ptr_b, Int32(1), stream)
    return _lg4_COMPILED[key]


def _lg4_v2_threads(S, R):
    return 256 if (S, R) == (5, 4) else 512


_lg4_MIX_LEAN_V2 = {(5, 1)}


def _lg4_make_mix_lean_v2(S, R, threads=512):
    ST_MODE = cute.nvgpu.StoreCacheMode.WRITE_BACK
    LD_MODE = cute.nvgpu.LoadCacheMode.ALWAYS
    # .cs (STREAMING) already implies an evict-first policy; PTX rejects
    # combining it with an explicit L1::evict_first modifier.
    LD_EVICT = cute.nvgpu.CacheEvictionPriority.EVICT_NORMAL
    """"Two-phase register-lean mix with warp-distributed inverse tails.

    The shipped kernel keeps every source fragment (`x0..x3`), every mixed
    accumulator (`m0..m3`) and every output-scale vector (`mm0..mm3`) live at
    the same time (82 registers at S=4, 88 at S=5, so only one CTA fits per SM
    at 512 threads).  Here the sumsq pass discards each source fragment, the mix
    pass reloads it from shared, and `mm = m * source_gain` is recomputed at the
    writeback instead of being kept.  Live FP32 values per thread drop from
    (S + 2R) * 8 to about (R + 3) * 8.

    Arithmetic and rounding order are identical to the shipped kernel.
    """
    vec = 8
    nvec = _lg4_D // (threads * vec)
    warps = threads // 32
    slots = S + R
    inv_slots = ((slots + 3) // 4) * 4
    smem_bytes = S * _lg4_D * 2 + warps * slots * 4 + inv_slots * 4 + 256

    @cute.kernel
    def kernel(history_0: cute.Tensor, history_1: cute.Tensor, history_2: cute.Tensor, history_3: cute.Tensor,
               current_tensor: cute.Tensor, mSc: cute.Tensor, source_gain: cute.Tensor, post_gain: cute.Tensor,
               output_0: cute.Tensor, output_1: cute.Tensor, output_2: cute.Tensor, output_3: cute.Tensor,
               view: cute.Layout, tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((warps, slots)), byte_alignment=4)
        sInv = smem.allocate_tensor(Float32, cute.make_layout((inv_slots,)), byte_alignment=4)
        sX = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((S, _lg4_D), order=(1, 0)),
                                  byte_alignment=16)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=128)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        thra = tiled_a.get_slice(tidx)
        catom_g = cute.make_copy_atom(cute.nvgpu.CopyG2ROp(), BFloat16, num_bits_per_copy=128,
                                      load_cache_mode=LD_MODE, l1c_evict_priority=LD_EVICT)
        catom_s = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), BFloat16, num_bits_per_copy=128,
                                      store_cache_mode=ST_MODE)
        tiled_g = cute.make_tiled_copy(catom_g, view, tl_shape)
        thrg = tiled_g.get_slice(tidx)
        tiled_s = cute.make_tiled_copy(catom_s, view, tl_shape)
        thrs = tiled_s.get_slice(tidx)
        srcs = [history_0, history_1, history_2, history_3][:S - 1] + [current_tensor]

        for i in cutlass.range_constexpr(S):
            cute.copy(gasync, thra.partition_S(cute.local_tile(srcs[i], tl_shape, (row, 0))),
                      thra.partition_D(cute.local_tile(sX, tl_shape, (i, 0))))
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.barrier()

        # ---- phase B: row sums of squares; every source fragment dies here
        for i in cutlass.range_constexpr(S):
            tile = cute.local_tile(sX, tl_shape, (i, 0))
            fr = cute.make_fragment_like(thr.partition_S(tile))
            cute.copy(catom, thr.partition_S(tile), fr)
            x = fr.load().to(Float32)
            sRed[warp, i] = cute.arch.warp_reduction(
                (x * x).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0), _lg4_ADD, threads_in_group=32)
        cute.arch.barrier()
        # warp i finishes source i's inverse, one broadcast instead of S
        # redundant cross-warp reductions in every warp (ord9 schedule).
        if warp < S:
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, warp]
            iv = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _lg4_ADD, threads_in_group=32) / _lg4_D + _lg4_EPS,
                fastmath=True)
            if lane == 0:
                sInv[warp] = iv
        cute.arch.barrier()
        inv = []
        for i in cutlass.range_constexpr(S):
            inv.append(sInv[i])

        # ---- phase D: mix; reload each source from shared once, R accumulators live
        m = []
        for r in cutlass.range_constexpr(R):
            m.append(Float32(0.0))
        for i in cutlass.range_constexpr(S):
            tile = cute.local_tile(sX, tl_shape, (i, 0))
            fr = cute.make_fragment_like(thr.partition_S(tile))
            cute.copy(catom, thr.partition_S(tile), fr)
            x = fr.load().to(Float32)
            for r in cutlass.range_constexpr(R):
                m[r] = m[r] + x * (mSc[row, r * S + i].to(Float32) * inv[i])

        # ---- phase E: output norms from the FP32 mixed value
        tSg = thrg.partition_S(cute.local_tile(source_gain, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom_g, tSg, frg)
        gs = frg.load().to(Float32)
        for r in cutlass.range_constexpr(R):
            mv = m[r] * gs
            sRed[warp, S + r] = cute.arch.warp_reduction(
                (mv * mv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                 reduction_profile=0), _lg4_ADD, threads_in_group=32)
        cute.arch.barrier()
        # warp r finishes role r's output inverse.
        if warp < R:
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + warp]
            iov = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _lg4_ADD, threads_in_group=32) / _lg4_D + _lg4_EPS,
                fastmath=True)
            if lane == 0:
                sInv[S + warp] = iov
        cute.arch.barrier()
        io = []
        for r in cutlass.range_constexpr(R):
            io.append(sInv[S + r])

        # ---- phase F: writeback; current is reloaded from shared, mm recomputed
        tSx = cute.local_tile(sX, tl_shape, (S - 1, 0))
        frc = cute.make_fragment_like(thr.partition_S(tSx))
        cute.copy(catom, thr.partition_S(tSx), frc)
        xc = frc.load().to(Float32)
        outs = [output_0, output_1, output_2, output_3][:R]
        for r in cutlass.range_constexpr(R):
            mv = m[r] * gs
            if S == 4:
                mv = mv.to(BFloat16).to(Float32)
            tO = thrs.partition_D(cute.local_tile(outs[r], tl_shape, (row, 0)))
            frO = cute.make_fragment_like(tO)
            gp = cute.make_fragment_like(frg)
            cute.copy(catom_g, thrg.partition_S(cute.local_tile(post_gain, tl_shape, (r, 0))), gp)
            frO.store((xc + (mv * io[r]) * gp.load().to(Float32)).to(BFloat16))
            cute.copy(catom_s, frO, tO)

    @cute.jit
    def launch(h0p: cute.Pointer, h1p: cute.Pointer, h2p: cute.Pointer, h3p: cute.Pointer,
               curp: cute.Pointer, scp: cute.Pointer, gsp: cute.Pointer, gpp: cute.Pointer,
               o0p: cute.Pointer, o1p: cute.Pointer, o2p: cute.Pointer, o3p: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _lg4_D)
        W = S * R
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _lg4_D), stride=(_lg4_D, 1)))
        mSc = cute.make_tensor(scp, cute.make_layout((M, W), stride=(W, 1)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _lg4_D), stride=(_lg4_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _lg4_D), stride=(_lg4_D, 1)))
        rs = _lg4_D
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _lg4_D), stride=(rs, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _lg4_D), stride=(rs, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _lg4_D), stride=(rs, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _lg4_D), stride=(rs, 1)))
        kernel(
            history_0,
            history_1,
            history_2,
            history_3,
            current_tensor,
            mSc,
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


def _lg4_get_mix_lean_v2(S, R, threads):
    key = ('lean_v2', S, R, threads)
    if key not in _lg4_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _lg4_make_mix_lean_v2(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _lg4_COMPILED[key] = cute.compile(
            launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f, ptr_b, ptr_b,
            ptr_b, ptr_b, ptr_b, ptr_b, Int32(1), stream)
    return _lg4_COMPILED[key]


def _lg4_lean_threads(S, R):
    return 512


_lg4_MIX_256 = {(5, 4), (3, 1)}


def _lg4_repoint(plan):
    """Re-point the M=4096 mix of a state-F plan."""
    S, R = plan.S, plan.R
    if plan.M <= plan.fused_max_rows:
        return plan
    if (S, R) in _lg4_MIX_V2:
        plan.mix_kind = 'base'
        plan.mix = _lg4_get_mix_v2(S, R, _lg4_v2_threads(S, R))
    elif (S, R) in _lg4_MIX_LEAN_V2:
        plan.mix_kind = 'lean'
        plan.mix = _lg4_get_mix_lean_v2(S, R, _lg4_lean_threads(S, R))
    elif (S, R) in _lg4_MIX_256:
        plan.mix_kind = 'base'
        plan.mix = _cute_get_mix(S, R, 256)
    return plan


_router5_COMPILED = {}


_router5_D = 4096


_router5_PRED = 8


_router5_ADD = operator.add


_router5_EPS = 1e-6


def _router5_make_router5_512_1(S, R, threads=512):
    BM = 1
    vec = 8
    nvec = _router5_D // (threads * vec)
    warps = threads // 32
    W = S * R
    slots = BM * (W + 1)
    tasks = BM * W
    rounds = (tasks + warps - 1) // warps
    stasks = BM * R
    srounds = (stasks + warps - 1) // warps
    smem_bytes = slots * warps * _router5_PRED * 4 + BM * W * 8 + W * W * 4 + 256
    _bmr = tuple(range(BM))

    @cute.kernel
    def kernel(current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, output_tensor: cute.Tensor, view: cute.Layout,
               tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _router5_PRED)),
                                    byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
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
        tX0 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 0, 0)))
        fr0 = cute.make_fragment_like(tX0)
        cute.copy(catom, tX0, fr0)
        xc0 = fr0.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc0 * xc0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- per-row inverse (redundant per warp) and BF16 router norm
        v0 = Float32(0.0)
        for _q0 in range(warps * _router5_PRED // 32):
            v0 = v0 + sRed[0, lane + _q0 * 32]
        invc0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v0, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf0 = (xc0 * invc0 * gr).to(BFloat16).to(Float32)
        # ---- W1: one 16 B fragment per channel feeds every row's dot
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom, tSw, frw)
            wv = frw.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (nf0 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 0 * W + w, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- BF16 -> GELU -> BF16 per (row, channel)
        for rd in cutlass.range_constexpr(rounds):
            t = rd * warps + warp
            if t < tasks:
                m = t // W
                ch = t % W
                v = Float32(0.0)
                for _q in range(warps * _router5_PRED // 32):
                    v = v + sRed[BM + m * W + ch, lane + _q * 32]
                h1 = cute.arch.warp_reduction(v, _router5_ADD, threads_in_group=32).to(
                    BFloat16).to(Float32)
                sH[m, ch] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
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
                shared_scores[m, w2] = cute.arch.warp_reduction(hv * w2v, _router5_ADD,
                                                         threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax per (row, role); probabilities to global FP32 [M, W]
        for rd in cutlass.range_constexpr(srounds):
            t = rd * warps + warp
            if t < stasks:
                m = t // R
                role = t % R
                lmax = shared_scores[m, role * S]
                if cutlass.const_expr(S > 1):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 1])
                if cutlass.const_expr(S > 2):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 2])
                if cutlass.const_expr(S > 3):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 3])
                if cutlass.const_expr(S > 4):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 4])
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
                    output_tensor[base] = (p0 / tot).to(BFloat16).to(Float32)
                else:
                    output_tensor[base] = p0 / tot
                if cutlass.const_expr(S > 1):
                    if cutlass.const_expr(S == 2):
                        output_tensor[base + 1] = (p1 / tot).to(BFloat16).to(Float32)
                    else:
                        output_tensor[base + 1] = p1 / tot
                if cutlass.const_expr(S > 2):
                    output_tensor[base + 2] = p2 / tot
                if cutlass.const_expr(S > 3):
                    output_tensor[base + 3] = p3 / tot
                if cutlass.const_expr(S > 4):
                    output_tensor[base + 4] = p4 / tot

    @cute.jit
    def launch(curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer,
               w2p: cute.Pointer, stp: cute.Pointer, outp: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _router5_D)
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _router5_D), stride=(_router5_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _router5_D), stride=(_router5_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _router5_D), stride=(_router5_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * W,), stride=(1,)))
        kernel(current_tensor, mGr, router_w1, router_w2, static_weight, output_tensor, view, tl_shape).launch(
            grid=[(M + BM - 1) // BM, 1, 1], block=[threads, 1, 1],
            smem=smem_bytes, stream=stream)

    return launch


def _router5_get_router5_512_1(S, R, threads=512):
    key = ('router5_512_1', S, R, threads)
    if key not in _router5_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _router5_make_router5_512_1(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _router5_COMPILED[key] = cute.compile(launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f,
                                      Int32(1), stream)
    return _router5_COMPILED[key]


def _router5_make_router5_512_2(S, R, threads=512):
    BM = 2
    vec = 8
    nvec = _router5_D // (threads * vec)
    warps = threads // 32
    W = S * R
    slots = BM * (W + 1)
    tasks = BM * W
    rounds = (tasks + warps - 1) // warps
    stasks = BM * R
    srounds = (stasks + warps - 1) // warps
    smem_bytes = slots * warps * _router5_PRED * 4 + BM * W * 8 + W * W * 4 + 256
    _bmr = tuple(range(BM))

    @cute.kernel
    def kernel(current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, output_tensor: cute.Tensor, view: cute.Layout,
               tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _router5_PRED)),
                                    byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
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
        tX0 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 0, 0)))
        fr0 = cute.make_fragment_like(tX0)
        cute.copy(catom, tX0, fr0)
        xc0 = fr0.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc0 * xc0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        tX1 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 1, 0)))
        fr1 = cute.make_fragment_like(tX1)
        cute.copy(catom, tX1, fr1)
        xc1 = fr1.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc1 * xc1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[1, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- per-row inverse (redundant per warp) and BF16 router norm
        v0 = Float32(0.0)
        for _q0 in range(warps * _router5_PRED // 32):
            v0 = v0 + sRed[0, lane + _q0 * 32]
        invc0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v0, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf0 = (xc0 * invc0 * gr).to(BFloat16).to(Float32)
        v1 = Float32(0.0)
        for _q1 in range(warps * _router5_PRED // 32):
            v1 = v1 + sRed[1, lane + _q1 * 32]
        invc1 = cute.math.rsqrt(
            cute.arch.warp_reduction(v1, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf1 = (xc1 * invc1 * gr).to(BFloat16).to(Float32)
        # ---- W1: one 16 B fragment per channel feeds every row's dot
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom, tSw, frw)
            wv = frw.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (nf0 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 0 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf1 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 1 * W + w, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- BF16 -> GELU -> BF16 per (row, channel)
        for rd in cutlass.range_constexpr(rounds):
            t = rd * warps + warp
            if t < tasks:
                m = t // W
                ch = t % W
                v = Float32(0.0)
                for _q in range(warps * _router5_PRED // 32):
                    v = v + sRed[BM + m * W + ch, lane + _q * 32]
                h1 = cute.arch.warp_reduction(v, _router5_ADD, threads_in_group=32).to(
                    BFloat16).to(Float32)
                sH[m, ch] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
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
                shared_scores[m, w2] = cute.arch.warp_reduction(hv * w2v, _router5_ADD,
                                                         threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax per (row, role); probabilities to global FP32 [M, W]
        for rd in cutlass.range_constexpr(srounds):
            t = rd * warps + warp
            if t < stasks:
                m = t // R
                role = t % R
                lmax = shared_scores[m, role * S]
                if cutlass.const_expr(S > 1):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 1])
                if cutlass.const_expr(S > 2):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 2])
                if cutlass.const_expr(S > 3):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 3])
                if cutlass.const_expr(S > 4):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 4])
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
                    output_tensor[base] = (p0 / tot).to(BFloat16).to(Float32)
                else:
                    output_tensor[base] = p0 / tot
                if cutlass.const_expr(S > 1):
                    if cutlass.const_expr(S == 2):
                        output_tensor[base + 1] = (p1 / tot).to(BFloat16).to(Float32)
                    else:
                        output_tensor[base + 1] = p1 / tot
                if cutlass.const_expr(S > 2):
                    output_tensor[base + 2] = p2 / tot
                if cutlass.const_expr(S > 3):
                    output_tensor[base + 3] = p3 / tot
                if cutlass.const_expr(S > 4):
                    output_tensor[base + 4] = p4 / tot

    @cute.jit
    def launch(curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer,
               w2p: cute.Pointer, stp: cute.Pointer, outp: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _router5_D)
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _router5_D), stride=(_router5_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _router5_D), stride=(_router5_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _router5_D), stride=(_router5_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * W,), stride=(1,)))
        kernel(current_tensor, mGr, router_w1, router_w2, static_weight, output_tensor, view, tl_shape).launch(
            grid=[(M + BM - 1) // BM, 1, 1], block=[threads, 1, 1],
            smem=smem_bytes, stream=stream)

    return launch


def _router5_get_router5_512_2(S, R, threads=512):
    key = ('router5_512_2', S, R, threads)
    if key not in _router5_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _router5_make_router5_512_2(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _router5_COMPILED[key] = cute.compile(launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f,
                                      Int32(1), stream)
    return _router5_COMPILED[key]


def _router5_make_router5_512_4(S, R, threads=512):
    BM = 4
    vec = 8
    nvec = _router5_D // (threads * vec)
    warps = threads // 32
    W = S * R
    slots = BM * (W + 1)
    tasks = BM * W
    rounds = (tasks + warps - 1) // warps
    stasks = BM * R
    srounds = (stasks + warps - 1) // warps
    smem_bytes = slots * warps * _router5_PRED * 4 + BM * W * 8 + W * W * 4 + 256
    _bmr = tuple(range(BM))

    @cute.kernel
    def kernel(current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, output_tensor: cute.Tensor, view: cute.Layout,
               tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _router5_PRED)),
                                    byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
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
        tX0 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 0, 0)))
        fr0 = cute.make_fragment_like(tX0)
        cute.copy(catom, tX0, fr0)
        xc0 = fr0.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc0 * xc0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        tX1 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 1, 0)))
        fr1 = cute.make_fragment_like(tX1)
        cute.copy(catom, tX1, fr1)
        xc1 = fr1.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc1 * xc1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[1, warp * 8 + lane // 4] = pval
        tX2 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 2, 0)))
        fr2 = cute.make_fragment_like(tX2)
        cute.copy(catom, tX2, fr2)
        xc2 = fr2.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc2 * xc2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[2, warp * 8 + lane // 4] = pval
        tX3 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 3, 0)))
        fr3 = cute.make_fragment_like(tX3)
        cute.copy(catom, tX3, fr3)
        xc3 = fr3.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc3 * xc3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[3, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- per-row inverse (redundant per warp) and BF16 router norm
        v0 = Float32(0.0)
        for _q0 in range(warps * _router5_PRED // 32):
            v0 = v0 + sRed[0, lane + _q0 * 32]
        invc0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v0, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf0 = (xc0 * invc0 * gr).to(BFloat16).to(Float32)
        v1 = Float32(0.0)
        for _q1 in range(warps * _router5_PRED // 32):
            v1 = v1 + sRed[1, lane + _q1 * 32]
        invc1 = cute.math.rsqrt(
            cute.arch.warp_reduction(v1, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf1 = (xc1 * invc1 * gr).to(BFloat16).to(Float32)
        v2 = Float32(0.0)
        for _q2 in range(warps * _router5_PRED // 32):
            v2 = v2 + sRed[2, lane + _q2 * 32]
        invc2 = cute.math.rsqrt(
            cute.arch.warp_reduction(v2, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf2 = (xc2 * invc2 * gr).to(BFloat16).to(Float32)
        v3 = Float32(0.0)
        for _q3 in range(warps * _router5_PRED // 32):
            v3 = v3 + sRed[3, lane + _q3 * 32]
        invc3 = cute.math.rsqrt(
            cute.arch.warp_reduction(v3, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf3 = (xc3 * invc3 * gr).to(BFloat16).to(Float32)
        # ---- W1: one 16 B fragment per channel feeds every row's dot
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom, tSw, frw)
            wv = frw.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (nf0 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 0 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf1 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 1 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf2 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 2 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf3 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 3 * W + w, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- BF16 -> GELU -> BF16 per (row, channel)
        for rd in cutlass.range_constexpr(rounds):
            t = rd * warps + warp
            if t < tasks:
                m = t // W
                ch = t % W
                v = Float32(0.0)
                for _q in range(warps * _router5_PRED // 32):
                    v = v + sRed[BM + m * W + ch, lane + _q * 32]
                h1 = cute.arch.warp_reduction(v, _router5_ADD, threads_in_group=32).to(
                    BFloat16).to(Float32)
                sH[m, ch] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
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
                shared_scores[m, w2] = cute.arch.warp_reduction(hv * w2v, _router5_ADD,
                                                         threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax per (row, role); probabilities to global FP32 [M, W]
        for rd in cutlass.range_constexpr(srounds):
            t = rd * warps + warp
            if t < stasks:
                m = t // R
                role = t % R
                lmax = shared_scores[m, role * S]
                if cutlass.const_expr(S > 1):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 1])
                if cutlass.const_expr(S > 2):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 2])
                if cutlass.const_expr(S > 3):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 3])
                if cutlass.const_expr(S > 4):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 4])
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
                    output_tensor[base] = (p0 / tot).to(BFloat16).to(Float32)
                else:
                    output_tensor[base] = p0 / tot
                if cutlass.const_expr(S > 1):
                    if cutlass.const_expr(S == 2):
                        output_tensor[base + 1] = (p1 / tot).to(BFloat16).to(Float32)
                    else:
                        output_tensor[base + 1] = p1 / tot
                if cutlass.const_expr(S > 2):
                    output_tensor[base + 2] = p2 / tot
                if cutlass.const_expr(S > 3):
                    output_tensor[base + 3] = p3 / tot
                if cutlass.const_expr(S > 4):
                    output_tensor[base + 4] = p4 / tot

    @cute.jit
    def launch(curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer,
               w2p: cute.Pointer, stp: cute.Pointer, outp: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _router5_D)
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _router5_D), stride=(_router5_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _router5_D), stride=(_router5_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _router5_D), stride=(_router5_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * W,), stride=(1,)))
        kernel(current_tensor, mGr, router_w1, router_w2, static_weight, output_tensor, view, tl_shape).launch(
            grid=[(M + BM - 1) // BM, 1, 1], block=[threads, 1, 1],
            smem=smem_bytes, stream=stream)

    return launch


def _router5_get_router5_512_4(S, R, threads=512):
    key = ('router5_512_4', S, R, threads)
    if key not in _router5_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _router5_make_router5_512_4(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _router5_COMPILED[key] = cute.compile(launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f,
                                      Int32(1), stream)
    return _router5_COMPILED[key]


def _router5_make_router5_512_8(S, R, threads=512):
    BM = 8
    vec = 8
    nvec = _router5_D // (threads * vec)
    warps = threads // 32
    W = S * R
    slots = BM * (W + 1)
    tasks = BM * W
    rounds = (tasks + warps - 1) // warps
    stasks = BM * R
    srounds = (stasks + warps - 1) // warps
    smem_bytes = slots * warps * _router5_PRED * 4 + BM * W * 8 + W * W * 4 + 256
    _bmr = tuple(range(BM))

    @cute.kernel
    def kernel(current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, output_tensor: cute.Tensor, view: cute.Layout,
               tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _router5_PRED)),
                                    byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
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
        tX0 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 0, 0)))
        fr0 = cute.make_fragment_like(tX0)
        cute.copy(catom, tX0, fr0)
        xc0 = fr0.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc0 * xc0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        tX1 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 1, 0)))
        fr1 = cute.make_fragment_like(tX1)
        cute.copy(catom, tX1, fr1)
        xc1 = fr1.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc1 * xc1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[1, warp * 8 + lane // 4] = pval
        tX2 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 2, 0)))
        fr2 = cute.make_fragment_like(tX2)
        cute.copy(catom, tX2, fr2)
        xc2 = fr2.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc2 * xc2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[2, warp * 8 + lane // 4] = pval
        tX3 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 3, 0)))
        fr3 = cute.make_fragment_like(tX3)
        cute.copy(catom, tX3, fr3)
        xc3 = fr3.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc3 * xc3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[3, warp * 8 + lane // 4] = pval
        tX4 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 4, 0)))
        fr4 = cute.make_fragment_like(tX4)
        cute.copy(catom, tX4, fr4)
        xc4 = fr4.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc4 * xc4).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[4, warp * 8 + lane // 4] = pval
        tX5 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 5, 0)))
        fr5 = cute.make_fragment_like(tX5)
        cute.copy(catom, tX5, fr5)
        xc5 = fr5.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc5 * xc5).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[5, warp * 8 + lane // 4] = pval
        tX6 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 6, 0)))
        fr6 = cute.make_fragment_like(tX6)
        cute.copy(catom, tX6, fr6)
        xc6 = fr6.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc6 * xc6).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[6, warp * 8 + lane // 4] = pval
        tX7 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 7, 0)))
        fr7 = cute.make_fragment_like(tX7)
        cute.copy(catom, tX7, fr7)
        xc7 = fr7.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc7 * xc7).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[7, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- per-row inverse (redundant per warp) and BF16 router norm
        v0 = Float32(0.0)
        for _q0 in range(warps * _router5_PRED // 32):
            v0 = v0 + sRed[0, lane + _q0 * 32]
        invc0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v0, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf0 = (xc0 * invc0 * gr).to(BFloat16).to(Float32)
        v1 = Float32(0.0)
        for _q1 in range(warps * _router5_PRED // 32):
            v1 = v1 + sRed[1, lane + _q1 * 32]
        invc1 = cute.math.rsqrt(
            cute.arch.warp_reduction(v1, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf1 = (xc1 * invc1 * gr).to(BFloat16).to(Float32)
        v2 = Float32(0.0)
        for _q2 in range(warps * _router5_PRED // 32):
            v2 = v2 + sRed[2, lane + _q2 * 32]
        invc2 = cute.math.rsqrt(
            cute.arch.warp_reduction(v2, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf2 = (xc2 * invc2 * gr).to(BFloat16).to(Float32)
        v3 = Float32(0.0)
        for _q3 in range(warps * _router5_PRED // 32):
            v3 = v3 + sRed[3, lane + _q3 * 32]
        invc3 = cute.math.rsqrt(
            cute.arch.warp_reduction(v3, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf3 = (xc3 * invc3 * gr).to(BFloat16).to(Float32)
        v4 = Float32(0.0)
        for _q4 in range(warps * _router5_PRED // 32):
            v4 = v4 + sRed[4, lane + _q4 * 32]
        invc4 = cute.math.rsqrt(
            cute.arch.warp_reduction(v4, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf4 = (xc4 * invc4 * gr).to(BFloat16).to(Float32)
        v5 = Float32(0.0)
        for _q5 in range(warps * _router5_PRED // 32):
            v5 = v5 + sRed[5, lane + _q5 * 32]
        invc5 = cute.math.rsqrt(
            cute.arch.warp_reduction(v5, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf5 = (xc5 * invc5 * gr).to(BFloat16).to(Float32)
        v6 = Float32(0.0)
        for _q6 in range(warps * _router5_PRED // 32):
            v6 = v6 + sRed[6, lane + _q6 * 32]
        invc6 = cute.math.rsqrt(
            cute.arch.warp_reduction(v6, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf6 = (xc6 * invc6 * gr).to(BFloat16).to(Float32)
        v7 = Float32(0.0)
        for _q7 in range(warps * _router5_PRED // 32):
            v7 = v7 + sRed[7, lane + _q7 * 32]
        invc7 = cute.math.rsqrt(
            cute.arch.warp_reduction(v7, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf7 = (xc7 * invc7 * gr).to(BFloat16).to(Float32)
        # ---- W1: one 16 B fragment per channel feeds every row's dot
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom, tSw, frw)
            wv = frw.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (nf0 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 0 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf1 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 1 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf2 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 2 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf3 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 3 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf4 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 4 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf5 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 5 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf6 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 6 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf7 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 7 * W + w, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- BF16 -> GELU -> BF16 per (row, channel)
        for rd in cutlass.range_constexpr(rounds):
            t = rd * warps + warp
            if t < tasks:
                m = t // W
                ch = t % W
                v = Float32(0.0)
                for _q in range(warps * _router5_PRED // 32):
                    v = v + sRed[BM + m * W + ch, lane + _q * 32]
                h1 = cute.arch.warp_reduction(v, _router5_ADD, threads_in_group=32).to(
                    BFloat16).to(Float32)
                sH[m, ch] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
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
                shared_scores[m, w2] = cute.arch.warp_reduction(hv * w2v, _router5_ADD,
                                                         threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax per (row, role); probabilities to global FP32 [M, W]
        for rd in cutlass.range_constexpr(srounds):
            t = rd * warps + warp
            if t < stasks:
                m = t // R
                role = t % R
                lmax = shared_scores[m, role * S]
                if cutlass.const_expr(S > 1):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 1])
                if cutlass.const_expr(S > 2):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 2])
                if cutlass.const_expr(S > 3):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 3])
                if cutlass.const_expr(S > 4):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 4])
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
                    output_tensor[base] = (p0 / tot).to(BFloat16).to(Float32)
                else:
                    output_tensor[base] = p0 / tot
                if cutlass.const_expr(S > 1):
                    if cutlass.const_expr(S == 2):
                        output_tensor[base + 1] = (p1 / tot).to(BFloat16).to(Float32)
                    else:
                        output_tensor[base + 1] = p1 / tot
                if cutlass.const_expr(S > 2):
                    output_tensor[base + 2] = p2 / tot
                if cutlass.const_expr(S > 3):
                    output_tensor[base + 3] = p3 / tot
                if cutlass.const_expr(S > 4):
                    output_tensor[base + 4] = p4 / tot

    @cute.jit
    def launch(curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer,
               w2p: cute.Pointer, stp: cute.Pointer, outp: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _router5_D)
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _router5_D), stride=(_router5_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _router5_D), stride=(_router5_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _router5_D), stride=(_router5_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * W,), stride=(1,)))
        kernel(current_tensor, mGr, router_w1, router_w2, static_weight, output_tensor, view, tl_shape).launch(
            grid=[(M + BM - 1) // BM, 1, 1], block=[threads, 1, 1],
            smem=smem_bytes, stream=stream)

    return launch


def _router5_get_router5_512_8(S, R, threads=512):
    key = ('router5_512_8', S, R, threads)
    if key not in _router5_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _router5_make_router5_512_8(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _router5_COMPILED[key] = cute.compile(launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f,
                                      Int32(1), stream)
    return _router5_COMPILED[key]


def _router5_make_router5_256_1(S, R, threads=256):
    BM = 1
    vec = 8
    nvec = _router5_D // (threads * vec)
    warps = threads // 32
    W = S * R
    slots = BM * (W + 1)
    tasks = BM * W
    rounds = (tasks + warps - 1) // warps
    stasks = BM * R
    srounds = (stasks + warps - 1) // warps
    smem_bytes = slots * warps * _router5_PRED * 4 + BM * W * 8 + W * W * 4 + 256
    _bmr = tuple(range(BM))

    @cute.kernel
    def kernel(current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, output_tensor: cute.Tensor, view: cute.Layout,
               tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _router5_PRED)),
                                    byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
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
        tX0 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 0, 0)))
        fr0 = cute.make_fragment_like(tX0)
        cute.copy(catom, tX0, fr0)
        xc0 = fr0.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc0 * xc0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- per-row inverse (redundant per warp) and BF16 router norm
        v0 = Float32(0.0)
        for _q0 in range(warps * _router5_PRED // 32):
            v0 = v0 + sRed[0, lane + _q0 * 32]
        invc0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v0, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf0 = (xc0 * invc0 * gr).to(BFloat16).to(Float32)
        # ---- W1: one 16 B fragment per channel feeds every row's dot
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom, tSw, frw)
            wv = frw.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (nf0 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 0 * W + w, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- BF16 -> GELU -> BF16 per (row, channel)
        for rd in cutlass.range_constexpr(rounds):
            t = rd * warps + warp
            if t < tasks:
                m = t // W
                ch = t % W
                v = Float32(0.0)
                for _q in range(warps * _router5_PRED // 32):
                    v = v + sRed[BM + m * W + ch, lane + _q * 32]
                h1 = cute.arch.warp_reduction(v, _router5_ADD, threads_in_group=32).to(
                    BFloat16).to(Float32)
                sH[m, ch] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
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
                shared_scores[m, w2] = cute.arch.warp_reduction(hv * w2v, _router5_ADD,
                                                         threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax per (row, role); probabilities to global FP32 [M, W]
        for rd in cutlass.range_constexpr(srounds):
            t = rd * warps + warp
            if t < stasks:
                m = t // R
                role = t % R
                lmax = shared_scores[m, role * S]
                if cutlass.const_expr(S > 1):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 1])
                if cutlass.const_expr(S > 2):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 2])
                if cutlass.const_expr(S > 3):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 3])
                if cutlass.const_expr(S > 4):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 4])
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
                    output_tensor[base] = (p0 / tot).to(BFloat16).to(Float32)
                else:
                    output_tensor[base] = p0 / tot
                if cutlass.const_expr(S > 1):
                    if cutlass.const_expr(S == 2):
                        output_tensor[base + 1] = (p1 / tot).to(BFloat16).to(Float32)
                    else:
                        output_tensor[base + 1] = p1 / tot
                if cutlass.const_expr(S > 2):
                    output_tensor[base + 2] = p2 / tot
                if cutlass.const_expr(S > 3):
                    output_tensor[base + 3] = p3 / tot
                if cutlass.const_expr(S > 4):
                    output_tensor[base + 4] = p4 / tot

    @cute.jit
    def launch(curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer,
               w2p: cute.Pointer, stp: cute.Pointer, outp: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _router5_D)
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _router5_D), stride=(_router5_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _router5_D), stride=(_router5_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _router5_D), stride=(_router5_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * W,), stride=(1,)))
        kernel(current_tensor, mGr, router_w1, router_w2, static_weight, output_tensor, view, tl_shape).launch(
            grid=[(M + BM - 1) // BM, 1, 1], block=[threads, 1, 1],
            smem=smem_bytes, stream=stream)

    return launch


def _router5_get_router5_256_1(S, R, threads=256):
    key = ('router5_256_1', S, R, threads)
    if key not in _router5_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _router5_make_router5_256_1(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _router5_COMPILED[key] = cute.compile(launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f,
                                      Int32(1), stream)
    return _router5_COMPILED[key]


def _router5_make_router5_256_2(S, R, threads=256):
    BM = 2
    vec = 8
    nvec = _router5_D // (threads * vec)
    warps = threads // 32
    W = S * R
    slots = BM * (W + 1)
    tasks = BM * W
    rounds = (tasks + warps - 1) // warps
    stasks = BM * R
    srounds = (stasks + warps - 1) // warps
    smem_bytes = slots * warps * _router5_PRED * 4 + BM * W * 8 + W * W * 4 + 256
    _bmr = tuple(range(BM))

    @cute.kernel
    def kernel(current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, output_tensor: cute.Tensor, view: cute.Layout,
               tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _router5_PRED)),
                                    byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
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
        tX0 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 0, 0)))
        fr0 = cute.make_fragment_like(tX0)
        cute.copy(catom, tX0, fr0)
        xc0 = fr0.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc0 * xc0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        tX1 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 1, 0)))
        fr1 = cute.make_fragment_like(tX1)
        cute.copy(catom, tX1, fr1)
        xc1 = fr1.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc1 * xc1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[1, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- per-row inverse (redundant per warp) and BF16 router norm
        v0 = Float32(0.0)
        for _q0 in range(warps * _router5_PRED // 32):
            v0 = v0 + sRed[0, lane + _q0 * 32]
        invc0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v0, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf0 = (xc0 * invc0 * gr).to(BFloat16).to(Float32)
        v1 = Float32(0.0)
        for _q1 in range(warps * _router5_PRED // 32):
            v1 = v1 + sRed[1, lane + _q1 * 32]
        invc1 = cute.math.rsqrt(
            cute.arch.warp_reduction(v1, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf1 = (xc1 * invc1 * gr).to(BFloat16).to(Float32)
        # ---- W1: one 16 B fragment per channel feeds every row's dot
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom, tSw, frw)
            wv = frw.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (nf0 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 0 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf1 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 1 * W + w, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- BF16 -> GELU -> BF16 per (row, channel)
        for rd in cutlass.range_constexpr(rounds):
            t = rd * warps + warp
            if t < tasks:
                m = t // W
                ch = t % W
                v = Float32(0.0)
                for _q in range(warps * _router5_PRED // 32):
                    v = v + sRed[BM + m * W + ch, lane + _q * 32]
                h1 = cute.arch.warp_reduction(v, _router5_ADD, threads_in_group=32).to(
                    BFloat16).to(Float32)
                sH[m, ch] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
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
                shared_scores[m, w2] = cute.arch.warp_reduction(hv * w2v, _router5_ADD,
                                                         threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax per (row, role); probabilities to global FP32 [M, W]
        for rd in cutlass.range_constexpr(srounds):
            t = rd * warps + warp
            if t < stasks:
                m = t // R
                role = t % R
                lmax = shared_scores[m, role * S]
                if cutlass.const_expr(S > 1):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 1])
                if cutlass.const_expr(S > 2):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 2])
                if cutlass.const_expr(S > 3):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 3])
                if cutlass.const_expr(S > 4):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 4])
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
                    output_tensor[base] = (p0 / tot).to(BFloat16).to(Float32)
                else:
                    output_tensor[base] = p0 / tot
                if cutlass.const_expr(S > 1):
                    if cutlass.const_expr(S == 2):
                        output_tensor[base + 1] = (p1 / tot).to(BFloat16).to(Float32)
                    else:
                        output_tensor[base + 1] = p1 / tot
                if cutlass.const_expr(S > 2):
                    output_tensor[base + 2] = p2 / tot
                if cutlass.const_expr(S > 3):
                    output_tensor[base + 3] = p3 / tot
                if cutlass.const_expr(S > 4):
                    output_tensor[base + 4] = p4 / tot

    @cute.jit
    def launch(curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer,
               w2p: cute.Pointer, stp: cute.Pointer, outp: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _router5_D)
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _router5_D), stride=(_router5_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _router5_D), stride=(_router5_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _router5_D), stride=(_router5_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * W,), stride=(1,)))
        kernel(current_tensor, mGr, router_w1, router_w2, static_weight, output_tensor, view, tl_shape).launch(
            grid=[(M + BM - 1) // BM, 1, 1], block=[threads, 1, 1],
            smem=smem_bytes, stream=stream)

    return launch


def _router5_get_router5_256_2(S, R, threads=256):
    key = ('router5_256_2', S, R, threads)
    if key not in _router5_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _router5_make_router5_256_2(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _router5_COMPILED[key] = cute.compile(launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f,
                                      Int32(1), stream)
    return _router5_COMPILED[key]


def _router5_make_router5_256_4(S, R, threads=256):
    BM = 4
    vec = 8
    nvec = _router5_D // (threads * vec)
    warps = threads // 32
    W = S * R
    slots = BM * (W + 1)
    tasks = BM * W
    rounds = (tasks + warps - 1) // warps
    stasks = BM * R
    srounds = (stasks + warps - 1) // warps
    smem_bytes = slots * warps * _router5_PRED * 4 + BM * W * 8 + W * W * 4 + 256
    _bmr = tuple(range(BM))

    @cute.kernel
    def kernel(current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, output_tensor: cute.Tensor, view: cute.Layout,
               tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _router5_PRED)),
                                    byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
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
        tX0 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 0, 0)))
        fr0 = cute.make_fragment_like(tX0)
        cute.copy(catom, tX0, fr0)
        xc0 = fr0.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc0 * xc0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        tX1 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 1, 0)))
        fr1 = cute.make_fragment_like(tX1)
        cute.copy(catom, tX1, fr1)
        xc1 = fr1.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc1 * xc1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[1, warp * 8 + lane // 4] = pval
        tX2 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 2, 0)))
        fr2 = cute.make_fragment_like(tX2)
        cute.copy(catom, tX2, fr2)
        xc2 = fr2.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc2 * xc2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[2, warp * 8 + lane // 4] = pval
        tX3 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 3, 0)))
        fr3 = cute.make_fragment_like(tX3)
        cute.copy(catom, tX3, fr3)
        xc3 = fr3.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc3 * xc3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[3, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- per-row inverse (redundant per warp) and BF16 router norm
        v0 = Float32(0.0)
        for _q0 in range(warps * _router5_PRED // 32):
            v0 = v0 + sRed[0, lane + _q0 * 32]
        invc0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v0, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf0 = (xc0 * invc0 * gr).to(BFloat16).to(Float32)
        v1 = Float32(0.0)
        for _q1 in range(warps * _router5_PRED // 32):
            v1 = v1 + sRed[1, lane + _q1 * 32]
        invc1 = cute.math.rsqrt(
            cute.arch.warp_reduction(v1, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf1 = (xc1 * invc1 * gr).to(BFloat16).to(Float32)
        v2 = Float32(0.0)
        for _q2 in range(warps * _router5_PRED // 32):
            v2 = v2 + sRed[2, lane + _q2 * 32]
        invc2 = cute.math.rsqrt(
            cute.arch.warp_reduction(v2, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf2 = (xc2 * invc2 * gr).to(BFloat16).to(Float32)
        v3 = Float32(0.0)
        for _q3 in range(warps * _router5_PRED // 32):
            v3 = v3 + sRed[3, lane + _q3 * 32]
        invc3 = cute.math.rsqrt(
            cute.arch.warp_reduction(v3, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf3 = (xc3 * invc3 * gr).to(BFloat16).to(Float32)
        # ---- W1: one 16 B fragment per channel feeds every row's dot
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom, tSw, frw)
            wv = frw.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (nf0 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 0 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf1 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 1 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf2 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 2 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf3 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 3 * W + w, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- BF16 -> GELU -> BF16 per (row, channel)
        for rd in cutlass.range_constexpr(rounds):
            t = rd * warps + warp
            if t < tasks:
                m = t // W
                ch = t % W
                v = Float32(0.0)
                for _q in range(warps * _router5_PRED // 32):
                    v = v + sRed[BM + m * W + ch, lane + _q * 32]
                h1 = cute.arch.warp_reduction(v, _router5_ADD, threads_in_group=32).to(
                    BFloat16).to(Float32)
                sH[m, ch] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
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
                shared_scores[m, w2] = cute.arch.warp_reduction(hv * w2v, _router5_ADD,
                                                         threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax per (row, role); probabilities to global FP32 [M, W]
        for rd in cutlass.range_constexpr(srounds):
            t = rd * warps + warp
            if t < stasks:
                m = t // R
                role = t % R
                lmax = shared_scores[m, role * S]
                if cutlass.const_expr(S > 1):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 1])
                if cutlass.const_expr(S > 2):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 2])
                if cutlass.const_expr(S > 3):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 3])
                if cutlass.const_expr(S > 4):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 4])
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
                    output_tensor[base] = (p0 / tot).to(BFloat16).to(Float32)
                else:
                    output_tensor[base] = p0 / tot
                if cutlass.const_expr(S > 1):
                    if cutlass.const_expr(S == 2):
                        output_tensor[base + 1] = (p1 / tot).to(BFloat16).to(Float32)
                    else:
                        output_tensor[base + 1] = p1 / tot
                if cutlass.const_expr(S > 2):
                    output_tensor[base + 2] = p2 / tot
                if cutlass.const_expr(S > 3):
                    output_tensor[base + 3] = p3 / tot
                if cutlass.const_expr(S > 4):
                    output_tensor[base + 4] = p4 / tot

    @cute.jit
    def launch(curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer,
               w2p: cute.Pointer, stp: cute.Pointer, outp: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _router5_D)
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _router5_D), stride=(_router5_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _router5_D), stride=(_router5_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _router5_D), stride=(_router5_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * W,), stride=(1,)))
        kernel(current_tensor, mGr, router_w1, router_w2, static_weight, output_tensor, view, tl_shape).launch(
            grid=[(M + BM - 1) // BM, 1, 1], block=[threads, 1, 1],
            smem=smem_bytes, stream=stream)

    return launch


def _router5_get_router5_256_4(S, R, threads=256):
    key = ('router5_256_4', S, R, threads)
    if key not in _router5_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _router5_make_router5_256_4(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _router5_COMPILED[key] = cute.compile(launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f,
                                      Int32(1), stream)
    return _router5_COMPILED[key]


def _router5_make_router5_128_1(S, R, threads=128):
    BM = 1
    vec = 8
    nvec = _router5_D // (threads * vec)
    warps = threads // 32
    W = S * R
    slots = BM * (W + 1)
    tasks = BM * W
    rounds = (tasks + warps - 1) // warps
    stasks = BM * R
    srounds = (stasks + warps - 1) // warps
    smem_bytes = slots * warps * _router5_PRED * 4 + BM * W * 8 + W * W * 4 + 256
    _bmr = tuple(range(BM))

    @cute.kernel
    def kernel(current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, output_tensor: cute.Tensor, view: cute.Layout,
               tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _router5_PRED)),
                                    byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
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
        tX0 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 0, 0)))
        fr0 = cute.make_fragment_like(tX0)
        cute.copy(catom, tX0, fr0)
        xc0 = fr0.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc0 * xc0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- per-row inverse (redundant per warp) and BF16 router norm
        v0 = Float32(0.0)
        for _q0 in range(warps * _router5_PRED // 32):
            v0 = v0 + sRed[0, lane + _q0 * 32]
        invc0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v0, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf0 = (xc0 * invc0 * gr).to(BFloat16).to(Float32)
        # ---- W1: one 16 B fragment per channel feeds every row's dot
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom, tSw, frw)
            wv = frw.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (nf0 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 0 * W + w, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- BF16 -> GELU -> BF16 per (row, channel)
        for rd in cutlass.range_constexpr(rounds):
            t = rd * warps + warp
            if t < tasks:
                m = t // W
                ch = t % W
                v = Float32(0.0)
                for _q in range(warps * _router5_PRED // 32):
                    v = v + sRed[BM + m * W + ch, lane + _q * 32]
                h1 = cute.arch.warp_reduction(v, _router5_ADD, threads_in_group=32).to(
                    BFloat16).to(Float32)
                sH[m, ch] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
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
                shared_scores[m, w2] = cute.arch.warp_reduction(hv * w2v, _router5_ADD,
                                                         threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax per (row, role); probabilities to global FP32 [M, W]
        for rd in cutlass.range_constexpr(srounds):
            t = rd * warps + warp
            if t < stasks:
                m = t // R
                role = t % R
                lmax = shared_scores[m, role * S]
                if cutlass.const_expr(S > 1):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 1])
                if cutlass.const_expr(S > 2):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 2])
                if cutlass.const_expr(S > 3):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 3])
                if cutlass.const_expr(S > 4):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 4])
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
                    output_tensor[base] = (p0 / tot).to(BFloat16).to(Float32)
                else:
                    output_tensor[base] = p0 / tot
                if cutlass.const_expr(S > 1):
                    if cutlass.const_expr(S == 2):
                        output_tensor[base + 1] = (p1 / tot).to(BFloat16).to(Float32)
                    else:
                        output_tensor[base + 1] = p1 / tot
                if cutlass.const_expr(S > 2):
                    output_tensor[base + 2] = p2 / tot
                if cutlass.const_expr(S > 3):
                    output_tensor[base + 3] = p3 / tot
                if cutlass.const_expr(S > 4):
                    output_tensor[base + 4] = p4 / tot

    @cute.jit
    def launch(curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer,
               w2p: cute.Pointer, stp: cute.Pointer, outp: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _router5_D)
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _router5_D), stride=(_router5_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _router5_D), stride=(_router5_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _router5_D), stride=(_router5_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * W,), stride=(1,)))
        kernel(current_tensor, mGr, router_w1, router_w2, static_weight, output_tensor, view, tl_shape).launch(
            grid=[(M + BM - 1) // BM, 1, 1], block=[threads, 1, 1],
            smem=smem_bytes, stream=stream)

    return launch


def _router5_get_router5_128_1(S, R, threads=128):
    key = ('router5_128_1', S, R, threads)
    if key not in _router5_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _router5_make_router5_128_1(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _router5_COMPILED[key] = cute.compile(launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f,
                                      Int32(1), stream)
    return _router5_COMPILED[key]


def _router5_make_router5_128_2(S, R, threads=128):
    BM = 2
    vec = 8
    nvec = _router5_D // (threads * vec)
    warps = threads // 32
    W = S * R
    slots = BM * (W + 1)
    tasks = BM * W
    rounds = (tasks + warps - 1) // warps
    stasks = BM * R
    srounds = (stasks + warps - 1) // warps
    smem_bytes = slots * warps * _router5_PRED * 4 + BM * W * 8 + W * W * 4 + 256
    _bmr = tuple(range(BM))

    @cute.kernel
    def kernel(current_tensor: cute.Tensor, mGr: cute.Tensor, router_w1: cute.Tensor, router_w2: cute.Tensor,
               static_weight: cute.Tensor, output_tensor: cute.Tensor, view: cute.Layout,
               tl_shape: cute.Shape):
        tidx, _, _ = cute.arch.thread_idx()
        blk, _, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        smem = utils.SmemAllocator()
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _router5_PRED)),
                                    byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        shared_scores = smem.allocate_tensor(Float32, cute.make_layout((BM, W)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((W * W,)), byte_alignment=4)
        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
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
        tX0 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 0, 0)))
        fr0 = cute.make_fragment_like(tX0)
        cute.copy(catom, tX0, fr0)
        xc0 = fr0.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc0 * xc0).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        tX1 = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (blk * BM + 1, 0)))
        fr1 = cute.make_fragment_like(tX1)
        cute.copy(catom, tX1, fr1)
        xc1 = fr1.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc1 * xc1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
            _router5_ADD, threads_in_group=4)
        sRed[1, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- per-row inverse (redundant per warp) and BF16 router norm
        v0 = Float32(0.0)
        for _q0 in range(warps * _router5_PRED // 32):
            v0 = v0 + sRed[0, lane + _q0 * 32]
        invc0 = cute.math.rsqrt(
            cute.arch.warp_reduction(v0, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf0 = (xc0 * invc0 * gr).to(BFloat16).to(Float32)
        v1 = Float32(0.0)
        for _q1 in range(warps * _router5_PRED // 32):
            v1 = v1 + sRed[1, lane + _q1 * 32]
        invc1 = cute.math.rsqrt(
            cute.arch.warp_reduction(v1, _router5_ADD, threads_in_group=32) / _router5_D + _router5_EPS,
            fastmath=True)
        nf1 = (xc1 * invc1 * gr).to(BFloat16).to(Float32)
        # ---- W1: one 16 B fragment per channel feeds every row's dot
        for w in cutlass.range_constexpr(W):
            tSw = thr.partition_S(cute.local_tile(router_w1, tl_shape, (w, 0)))
            frw = cute.make_fragment_like(tSw)
            cute.copy(catom, tSw, frw)
            wv = frw.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (nf0 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 0 * W + w, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (nf1 * wv).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                    reduction_profile=0),
                _router5_ADD, threads_in_group=4)
            sRed[BM + 1 * W + w, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- BF16 -> GELU -> BF16 per (row, channel)
        for rd in cutlass.range_constexpr(rounds):
            t = rd * warps + warp
            if t < tasks:
                m = t // W
                ch = t % W
                v = Float32(0.0)
                for _q in range(warps * _router5_PRED // 32):
                    v = v + sRed[BM + m * W + ch, lane + _q * 32]
                h1 = cute.arch.warp_reduction(v, _router5_ADD, threads_in_group=32).to(
                    BFloat16).to(Float32)
                sH[m, ch] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476))).to(
                    BFloat16).to(Float32)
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
                shared_scores[m, w2] = cute.arch.warp_reduction(hv * w2v, _router5_ADD,
                                                         threads_in_group=32).to(
                    BFloat16).to(Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax per (row, role); probabilities to global FP32 [M, W]
        for rd in cutlass.range_constexpr(srounds):
            t = rd * warps + warp
            if t < stasks:
                m = t // R
                role = t % R
                lmax = shared_scores[m, role * S]
                if cutlass.const_expr(S > 1):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 1])
                if cutlass.const_expr(S > 2):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 2])
                if cutlass.const_expr(S > 3):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 3])
                if cutlass.const_expr(S > 4):
                    lmax = _max_fp32(lmax, shared_scores[m, role * S + 4])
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
                    output_tensor[base] = (p0 / tot).to(BFloat16).to(Float32)
                else:
                    output_tensor[base] = p0 / tot
                if cutlass.const_expr(S > 1):
                    if cutlass.const_expr(S == 2):
                        output_tensor[base + 1] = (p1 / tot).to(BFloat16).to(Float32)
                    else:
                        output_tensor[base + 1] = p1 / tot
                if cutlass.const_expr(S > 2):
                    output_tensor[base + 2] = p2 / tot
                if cutlass.const_expr(S > 3):
                    output_tensor[base + 3] = p3 / tot
                if cutlass.const_expr(S > 4):
                    output_tensor[base + 4] = p4 / tot

    @cute.jit
    def launch(curp: cute.Pointer, grp: cute.Pointer, w1p: cute.Pointer,
               w2p: cute.Pointer, stp: cute.Pointer, outp: cute.Pointer,
               M: Int32, stream):
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, _router5_D)
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _router5_D), stride=(_router5_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _router5_D), stride=(_router5_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _router5_D), stride=(_router5_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        output_tensor = cute.make_tensor(outp, cute.make_layout((M * W,), stride=(1,)))
        kernel(current_tensor, mGr, router_w1, router_w2, static_weight, output_tensor, view, tl_shape).launch(
            grid=[(M + BM - 1) // BM, 1, 1], block=[threads, 1, 1],
            smem=smem_bytes, stream=stream)

    return launch


def _router5_get_router5_128_2(S, R, threads=128):
    key = ('router5_128_2', S, R, threads)
    if key not in _router5_COMPILED:
        from cuda.bindings.driver import CUstream
        launch = _router5_make_router5_128_2(S, R, threads)
        ptr_b = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
        ptr_f = make_ptr(Float32, 4, cute.AddressSpace.gmem, assumed_align=4)
        stream = CUstream(torch.cuda.current_stream().cuda_stream)
        _router5_COMPILED[key] = cute.compile(launch, ptr_b, ptr_b, ptr_b, ptr_b, ptr_b, ptr_f,
                                      Int32(1), stream)
    return _router5_COMPILED[key]


_router5_ROUTER_GETTERS = {(512, 1): _router5_get_router5_512_1, (512, 2): _router5_get_router5_512_2,
                   (512, 4): _router5_get_router5_512_4, (512, 8): _router5_get_router5_512_8,
                   (256, 1): _router5_get_router5_256_1, (256, 2): _router5_get_router5_256_2,
                   (256, 4): _router5_get_router5_256_4, (128, 1): _router5_get_router5_128_1,
                   (128, 2): _router5_get_router5_128_2}


def _router5_get_router5(S, R, threads=512, BM=4):
    return _router5_ROUTER_GETTERS[(threads, BM)](S, R, threads)


_fintail5_COMPILED = {}


_fintail5_D = _cute_D


_fintail5_ADD = _cute_ADD


_fintail5_EPS = _cute_EPS


_batch5_kernels_COMPILED = {}


_batch5_kernels_D = _cute_D


_batch5_kernels_PRED = 8   # group partials per warp (GROUP=4)


_batch5_kernels_ADD = _cute_ADD


_batch5_kernels_EPS = _cute_EPS


_lean5_kernels_COMPILED = {}


_lean5_kernels_D = _cute_D


_lean5_kernels_PRED = 8   # group partials per warp (GROUP=4)


_lean5_kernels_ADD = _cute_ADD


_lean5_kernels_EPS = _cute_EPS


def _lean5_kernels_make_fused9_lean_np(S, R, threads=512):
    """One kernel per row; v1 arithmetic, warp-distributed final reductions.

    cache=True keeps W1 (streamed once per CTA) out of L1 and pins the reused gamma/gain rows with evict-last
    (`wiki/techniques/cache-policy.md`). w1_f32=True reads a prepare()-time FP32 copy of router_w1 (BF16->FP32 is exact,
    so the dot is unchanged) instead of converting 8 BF16 per channel per thread.
    """
    vec = 8 if threads <= 512 else 4
    nvec = _lean5_kernels_D // (threads * vec)
    warps = threads // 32
    W = S * R
    nr = S + R
    slots = nr + W
    rounds = (W + warps - 1) // warps
    # The smem allocator rounds every buffer up to 16 B; pad the inverse slot array
    # to a 16 B multiple and keep 256 B of headroom so the launch never under-requests.
    inv_slots = ((S + R + 1 + 3) // 4) * 4
    smem_bytes = warps * _lean5_kernels_PRED * slots * 4 + (3 * W + W * W) * 4 + inv_slots * 4 + 256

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
        sRed = smem.allocate_tensor(Float32, cute.make_layout((slots, warps * _lean5_kernels_PRED)), byte_alignment=4)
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
            _lean5_kernels_ADD, threads_in_group=4)
        sRed[0, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 2):
            tX_fr1 = thr.partition_S(cute.local_tile(history_1, tl_shape, (row, 0)))
            fr1 = cute.make_fragment_like(tX_fr1)
            cute.copy(catom, tX_fr1, fr1)
            x1 = fr1.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _lean5_kernels_ADD, threads_in_group=4)
            sRed[1, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 3):
            tX_fr2 = thr.partition_S(cute.local_tile(history_2, tl_shape, (row, 0)))
            fr2 = cute.make_fragment_like(tX_fr2)
            cute.copy(catom, tX_fr2, fr2)
            x2 = fr2.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _lean5_kernels_ADD, threads_in_group=4)
            sRed[2, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(S > 4):
            tX_fr3 = thr.partition_S(cute.local_tile(history_3, tl_shape, (row, 0)))
            fr3 = cute.make_fragment_like(tX_fr3)
            cute.copy(catom, tX_fr3, fr3)
            x3 = fr3.load().to(Float32)
            pval = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                _lean5_kernels_ADD, threads_in_group=4)
            sRed[3, warp * 8 + lane // 4] = pval
        tX_frc = thr.partition_S(cute.local_tile(current_tensor, tl_shape, (row, 0)))
        frc = cute.make_fragment_like(tX_frc)
        cute.copy(catom, tX_frc, frc)
        xc = frc.load().to(Float32)
        pval = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            _lean5_kernels_ADD, threads_in_group=4)
        sRed[S - 1, warp * 8 + lane // 4] = pval
        cute.arch.barrier()

        # ---- inverses: current redundant (feeds nf without a barrier), history
        #      source i on warp i and published in sInv for the mix.
        v = Float32(0.0)
        for _q0 in range(warps * _lean5_kernels_PRED // 32):
            v = v + sRed[S - 1, lane + _q0 * 32]
        invc = cute.math.rsqrt(
            cute.arch.warp_reduction(v, _lean5_kernels_ADD, threads_in_group=32) / _lean5_kernels_D
            + _lean5_kernels_EPS,
            fastmath=True,
        )
        if cutlass.const_expr(S > 1):
            if warp < S - 1:
                vh = Float32(0.0)
                for _q1 in range(warps * _lean5_kernels_PRED // 32):
                    vh = vh + sRed[warp, lane + _q1 * 32]
                sInv[warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(vh, _lean5_kernels_ADD, threads_in_group=32) / _lean5_kernels_D
                    + _lean5_kernels_EPS,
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
                _lean5_kernels_ADD, threads_in_group=4)
            sRed[nr + w, warp * 8 + lane // 4] = pval
        if tidx < W * W:
            sW2[tidx] = router_w2[tidx].to(Float32)
        cute.arch.barrier()

        # ---- channel w finished by warp w (was: all W serially in every warp)
        for rd in cutlass.range_constexpr(rounds):
            w = rd * warps + warp
            if w < W:
                v = Float32(0.0)
                for _q2 in range(warps * _lean5_kernels_PRED // 32):
                    v = v + sRed[nr + w, lane + _q2 * 32]
                h1 = cute.arch.warp_reduction(v, _lean5_kernels_ADD, threads_in_group=32).to(BFloat16).to(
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
                shared_scores[w2] = cute.arch.warp_reduction(hv * wv, _lean5_kernels_ADD,
                                                      threads_in_group=32).to(BFloat16).to(
                    Float32) + static_weight[w2].to(Float32)
        cute.arch.barrier()

        # ---- softmax: role r on warp r (was: all R roles in every warp)
        if warp < R:
            lmax = shared_scores[warp * S]
            if cutlass.const_expr(S > 1):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 1])
            if cutlass.const_expr(S > 2):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 2])
            if cutlass.const_expr(S > 3):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 3])
            if cutlass.const_expr(S > 4):
                lmax = _max_fp32(lmax, shared_scores[warp * S + 4])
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
            _lean5_kernels_ADD, threads_in_group=4)
        sRed[S, warp * 8 + lane // 4] = pval
        if cutlass.const_expr(R > 1):
            mm1 = m1 * gs
            mm2 = m2 * gs
            mm3 = m3 * gs
            pval = cute.arch.warp_reduction(
                (mm1 * mm1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                _lean5_kernels_ADD, threads_in_group=4)
            sRed[S + 1, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (mm2 * mm2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                _lean5_kernels_ADD, threads_in_group=4)
            sRed[S + 2, warp * 8 + lane // 4] = pval
            pval = cute.arch.warp_reduction(
                (mm3 * mm3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                                   reduction_profile=0),
                _lean5_kernels_ADD, threads_in_group=4)
            sRed[S + 3, warp * 8 + lane // 4] = pval
        cute.arch.barrier()
        if cutlass.const_expr(R > 2):
            # role r output inverse on warp r, published for the writeback
            if warp < R:
                v = Float32(0.0)
                for _q3 in range(warps * _lean5_kernels_PRED // 32):
                    v = v + sRed[S + warp, lane + _q3 * 32]
                sInv[S + warp] = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _lean5_kernels_ADD, threads_in_group=32) / _lean5_kernels_D
                    + _lean5_kernels_EPS,
                    fastmath=True,
                )
            cute.arch.barrier()
            io0 = sInv[S]
            io1 = sInv[S + 1]
            io2 = sInv[S + 2]
            io3 = sInv[S + 3]
        else:
            v = Float32(0.0)
            for _q4 in range(warps * _lean5_kernels_PRED // 32):
                v = v + sRed[S, lane + _q4 * 32]
            io0 = cute.math.rsqrt(
                cute.arch.warp_reduction(v, _lean5_kernels_ADD, threads_in_group=32) / _lean5_kernels_D
                + _lean5_kernels_EPS,
                fastmath=True,
            )
            io1 = Float32(0.0)
            io2 = Float32(0.0)
            io3 = Float32(0.0)
            if cutlass.const_expr(R > 1):
                v = Float32(0.0)
                for _q5 in range(warps * _lean5_kernels_PRED // 32):
                    v = v + sRed[S + 1, lane + _q5 * 32]
                io1 = cute.math.rsqrt(
                    cute.arch.warp_reduction(v, _lean5_kernels_ADD, threads_in_group=32) / _lean5_kernels_D
                    + _lean5_kernels_EPS,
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
        tl_shape = (1, _lean5_kernels_D)
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, _lean5_kernels_D), stride=(_lean5_kernels_D, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, _lean5_kernels_D), stride=(_lean5_kernels_D, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, _lean5_kernels_D), stride=(_lean5_kernels_D, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, _lean5_kernels_D), stride=(_lean5_kernels_D, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, _lean5_kernels_D), stride=(_lean5_kernels_D, 1)))
        mGr = cute.make_tensor(grp, cute.make_layout((1, _lean5_kernels_D), stride=(_lean5_kernels_D, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((W, _lean5_kernels_D), stride=(_lean5_kernels_D, 1)))
        router_w2 = cute.make_tensor(w2p, cute.make_layout((W * W,), stride=(1,)))
        static_weight = cute.make_tensor(stp, cute.make_layout((W,), stride=(1,)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, _lean5_kernels_D), stride=(_lean5_kernels_D, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, _lean5_kernels_D), stride=(_lean5_kernels_D, 1)))
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, _lean5_kernels_D), stride=(_lean5_kernels_D, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, _lean5_kernels_D), stride=(_lean5_kernels_D, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, _lean5_kernels_D), stride=(_lean5_kernels_D, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, _lean5_kernels_D), stride=(_lean5_kernels_D, 1)))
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


class _broad5_Plan(_broad4_final_Plan):
    def __init__(self, current, history, weights, clock):
        rows = int(current.shape[0])
        self._router_bm = int(_cute_ROUTER_BM)
        self._cute_router = bool(0)
        self._r5_bm = int(_broad5_R5_BM)
        self._r5_threads = int(_broad5_R5_THREADS)
        default_two = weights['static_weight'].shape == (4, 5) and rows == 512
        self._twophase = (bool(0) or default_two) and rows > 128
        if self._twophase and rows % self._r5_bm:
            self._twophase = False
        if self._twophase:
            self._cute_router = bool(1)
        self.fused_max_rows = 128 if self._twophase else _cute_FUSED_MAX_M
        if not self._twophase:
            super().__init__(current, history, weights, clock)
            _lg4_repoint(self)
            return
        super().__init__(current, history, weights, clock)
        _lg4_repoint(self)
        if self._cute_router:
            self._r5 = _router5_get_router5(self.S, self.R, self._r5_threads, self._r5_bm)

    def __call__(self):
        if not getattr(self, '_twophase', False):
            return super().__call__()
        import triton
        from cuda.bindings.driver import CUstream
        stream = torch.cuda.current_stream().cuda_stream
        S, R, W, M = self.S, self.R, self.W, self.M
        if getattr(self, '_cute_router', False):
            if not hasattr(self, '_probs_flat'):
                self._probs_flat = self.probs.view(-1)
            self._r5(self._p(self.x, BFloat16), self._p(self.grn, BFloat16),
                     self._p(self.w1, BFloat16), self._p(self.w2flat, BFloat16),
                     self._p(self.stflat, BFloat16), self._p(self._probs_flat, Float32),
                     Int32(M), CUstream(stream))
        else:
            _cute_router_kernel[(triton.cdiv(M, self._router_bm),)](
                self.x, self.rn, self.w1, self.w2, self.st, self.probs, M,
                S=S, R=R, W=W, BM=self._router_bm, BK=256, BN=16 if W <= 16 else 32,
                num_warps=4, num_stages=3)
        args = (self._p(self.hs[0], BFloat16), self._p(self.hs[1], BFloat16),
                self._p(self.hs[2], BFloat16), self._p(self.hs[3], BFloat16),
                self._p(self.x, BFloat16), self._p(self.probs, Float32),
                self._p(self.gs, BFloat16), self._p(self.gp, BFloat16),
                self._p(self.out4[0], BFloat16), self._p(self.out4[1], BFloat16),
                self._p(self.out4[2], BFloat16), self._p(self.out4[3], BFloat16))
        if self.mix_kind == 'pipe':
            self.mix(*args, Int32(M), Int32(self.pipe_ctas), CUstream(stream))
        else:
            self.mix(*args, Int32(M), CUstream(stream))
        return tuple(o.view_as(self._current) for o in self.out4)

    def _select_fused(self):
        (M, S, R) = (self.M, self.S, self.R)
        if M <= 128:
            if R == 1:
                self.fused3 = _ord9_get_fused9_np(S, R, 512)
            elif (S, R) in _broad4_final_PRED_SMALL:
                self.fused3 = _pred4n_get_fused9_pred_pf(S, R, 512)
            elif (S, R) == (4, 4):
                self.fused3 = _ord9_get_fused9_pf(S, R, 512)
            else:
                raise AssertionError((S, R))
        elif M <= 512:
            t = 512
            if (S, R) in _broad4_final_PRED_M512:
                if R == 1:
                    self.fused3 = _pred4n_get_fused9_pred_np(S, R, 512)
                else:
                    self.fused3 = _pred4n_get_fused9_pred_np(S, R, 512)
            elif (S, R) in _broad4_final_WIN_M512:
                self.fused3 = _winner_get_fused9_win_np(S, R, 256)
            elif R == 1:
                self.fused3 = _pred4n_get_fused9_pred_pf(S, R, t)
            elif S == 3:
                self.fused3 = _ord9_get_fused9_np(S, R, 256)
            else:
                self.fused3 = _lean5_kernels_get_fused9_lean_np(S, R, t)
        else:
            _ord9_Plan._select_fused(self)


def prepare_large_row_inputs(name, kw):
    if name != 'self_mudd':
        raise KeyError(name)
    return _broad5_Plan(kw['current'], kw['history'], kw['weights'], kw['clock'])
