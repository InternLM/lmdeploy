# Copyright (c) OpenMMLab. All rights reserved.
"""Large-row Hopper BF16 Self-MUDD CuTe plans (``M * R > 132``)."""
from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
import triton
import triton.language as tl
from cutlass import BFloat16, Float32, Int32
from cutlass.cute.runtime import make_ptr
from triton.language.extra.cuda import libdevice

from .hopper_dsl import ADD, DEFAULT_EPS, HIDDEN_DIM, max_fp32, min_i32
from .hopper_fused_plans import select_fused_kernel
from .hopper_router5 import get_router5

_FUSED_MAX_M = 512
_LARGE_ROW_RT_BM = 16  # rows per CTA
_LARGE_ROW_RT_THREADS = 512
_LARGE_ROW_SD = HIDDEN_DIM + 8  # padded shared row stride: 8 BF16 = 4 banks/row, conflict-free
_CUTE_ROUTER_BM = 32
_R5_BM = 2
_R5_THREADS = 256
_LG4_MIX_V2 = frozenset({(2, 4), (3, 4), (4, 4), (5, 4)})
_LG4_MIX_LEAN_V2 = frozenset({(5, 1)})
_LG4_MIX_256 = frozenset({(5, 4), (3, 1)})
_large_row_COMPILED = {}
_lg4_COMPILED = {}


def _large_row_router_active(plan):
    # Outer CuTe router handles M > 512 when rows divide evenly into 16-row tiles.
    return plan.M > _FUSED_MAX_M and plan.M % _LARGE_ROW_RT_BM == 0


def _large_row_router_threads(S, R):
    # 512 threads (16 warps) measured fastest on Hopper; 1024 needs 8B staging and 32-warp barriers.
    return _LARGE_ROW_RT_THREADS


def _large_row_make_router(S, R, threads=_LARGE_ROW_RT_THREADS, dbg=False):
    W = S * R
    NT = (W + 7) // 8
    NPAD = NT * 8
    warps = threads // 32
    KT = 16 * warps          # K columns per k-tile (one k16 atom per warp)
    ktiles = HIDDEN_DIM // KT
    vec = 8 if threads <= 512 else 4
    nvec = HIDDEN_DIM // (threads * vec)
    sq_split = max(1, warps // _LARGE_ROW_RT_BM)      # warps that cooperate on one row's sumsq
    sq_cols = HIDDEN_DIM // sq_split
    nchunk = sq_cols // (32 * vec)
    smem_bytes = (
        _LARGE_ROW_RT_BM * _LARGE_ROW_SD * 2
        + warps * _LARGE_ROW_RT_BM * NPAD * 4
        + warps * _LARGE_ROW_RT_BM * 4
        + _LARGE_ROW_RT_BM * 4
        + NPAD * NPAD * 4
        + 2 * _LARGE_ROW_RT_BM * NPAD * 4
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
            cute.make_layout((_LARGE_ROW_RT_BM, HIDDEN_DIM), stride=(_LARGE_ROW_SD, 1)),
            byte_alignment=16,
        )
        sC = smem.allocate_tensor(Float32, cute.make_layout((warps, _LARGE_ROW_RT_BM, NPAD)),
                                  byte_alignment=4)
        sSq = smem.allocate_tensor(Float32, cute.make_layout((warps,)), byte_alignment=4)
        sInv = smem.allocate_tensor(Float32, cute.make_layout((_LARGE_ROW_RT_BM,)), byte_alignment=4)
        sW2 = smem.allocate_tensor(Float32, cute.make_layout((NPAD * NPAD,)), byte_alignment=4)
        sH = smem.allocate_tensor(Float32, cute.make_layout((_LARGE_ROW_RT_BM, NPAD)), byte_alignment=4)
        sSC = smem.allocate_tensor(Float32, cute.make_layout((_LARGE_ROW_RT_BM, NPAD)), byte_alignment=4)

        catom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16,
                                    num_bits_per_copy=16 * vec)
        gasync = cute.make_copy_atom(cute.nvgpu.cpasync.CopyG2SOp(), BFloat16,
                                     num_bits_per_copy=16 * vec)
        view = cute.make_layout(((threads, 1), (vec, nvec)),
                                stride=((vec, 1), (1, vec * threads)))
        tl_shape = (1, HIDDEN_DIM)
        tiled = cute.make_tiled_copy(catom, view, tl_shape)
        thr = tiled.get_slice(tidx)
        tiled_a = cute.make_tiled_copy(gasync, view, tl_shape)
        thra = tiled_a.get_slice(tidx)
        # one warp owns a whole row for the sumsq pass: 16 chunks of 8 per lane
        view32 = cute.make_layout(((32, 1), (vec, nchunk)),
                                  stride=((vec, 1), (1, vec * 32)))
        tiled32 = cute.make_tiled_copy(catom, view32, (1, sq_cols))
        thr32 = tiled32.get_slice(lane)

        row0 = bid * _LARGE_ROW_RT_BM

        # ---- stage: `current` rows once, coalesced 128-bit async copies
        for r in cutlass.range_constexpr(_LARGE_ROW_RT_BM):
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
        if warp < _LARGE_ROW_RT_BM * sq_split:
            row = warp % _LARGE_ROW_RT_BM
            part = warp // _LARGE_ROW_RT_BM
            sXr = cute.local_tile(sX, (1, sq_cols), (row, part))
            fr = cute.make_fragment_like(thr32.partition_S(sXr))
            cute.copy(catom, thr32.partition_S(sXr), fr)
            x = fr.load().to(Float32)
            sSq[warp] = cute.arch.warp_reduction(
                (x * x).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0),
                               reduction_profile=0), ADD, threads_in_group=32)
        cute.arch.barrier()
        if tidx < _LARGE_ROW_RT_BM:
            v = Float32(0.0)
            for part in cutlass.range_constexpr(sq_split):
                v = v + sSq[part * _LARGE_ROW_RT_BM + tidx]
            sInv[tidx] = cute.math.rsqrt(v / HIDDEN_DIM + DEFAULT_EPS, fastmath=True)
            if cutlass.const_expr(dbg):
                mDbgInv[row0 + tidx] = sInv[tidx]
        cute.arch.barrier()

        # ---- normalise in place: bf16(x * inv * gamma), gamma = bf16(router_norm+1)
        tSg = thr.partition_S(cute.local_tile(router_gain_tensor, tl_shape, (0, 0)))
        frg = cute.make_fragment_like(tSg)
        cute.copy(catom, tSg, frg)
        gv = frg.load().to(Float32)
        for r in cutlass.range_constexpr(_LARGE_ROW_RT_BM):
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
            tCsA = thr_mma.partition_A(cute.local_tile(sX, (_LARGE_ROW_RT_BM, KT), (0, k)))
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
        if tidx < _LARGE_ROW_RT_BM * NPAD:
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
        if warp < _LARGE_ROW_RT_BM:
            if lane < NPAD:
                h1 = sSC[warp, lane].to(BFloat16).to(Float32)
                sH[warp, lane] = (h1 * 0.5 * (1.0 + cute.math.erf(h1 * 0.7071067811865476)))\
                    .to(BFloat16).to(Float32)
        cute.arch.barrier()
        # ---- W2 GEMV: score_n = sum_j h_j * w2[n, j], bf16 -> fp32 + static
        if warp < _LARGE_ROW_RT_BM:
            if lane < W:
                a = Float32(0.0)
                for jj in cutlass.range_constexpr(W):
                    a = a + sH[warp, jj] * sW2[lane * NPAD + jj]
                sSC[warp, lane] = a.to(BFloat16).to(Float32) + static_weight[lane].to(Float32)
        cute.arch.barrier()
        # ---- per-role softmax (lane r owns role r), fp32 exp, S=2 bf16 probs
        if warp < _LARGE_ROW_RT_BM:
            if lane < R:
                mx = sSC[warp, lane * S]
                for s in cutlass.range_constexpr(1, S):
                    mx = max_fp32(mx, sSC[warp, lane * S + s])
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
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_gain_tensor = cute.make_tensor(grnp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        router_w1 = cute.make_tensor(w1p, cute.make_layout((NPAD, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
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
        ).launch(grid=[M // _LARGE_ROW_RT_BM, 1, 1], block=[threads, 1, 1], smem=smem_bytes, stream=stream)

    return launch


def _large_row_get_router(S, R, dbg=False, threads=None):
    threads = threads or _LARGE_ROW_RT_THREADS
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
    threads = threads or _LARGE_ROW_RT_THREADS
    warps = threads // 32
    KT = 16 * warps
    ktiles = HIDDEN_DIM // KT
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
            # Fall back to the inner plan when the outer CuTe router is inactive (e.g. fused M<=512 or M%16!=0).
            return inner()
        from cuda.bindings.driver import CUstream
        stream = torch.cuda.current_stream().cuda_stream
        bf, f32 = BFloat16, Float32
        junk = self._p(inner.probs, f32)
        # Large M (e.g. 1024/4096): materialize [M, R*S] probabilities, then mix raw sources in a second pass.
        # Organize router projections in 16-row tiles so only the compact probability table crosses between kernels,
        # avoiding 4096-wide per-role intermediate writes.
        self.router(self._p(inner.x, bf), self._p(self.grn1, bf), self._p(self.w1p, bf),
                    self._p(self.w1f, bf), self._p(self.w2p, bf), self._p(self.st, bf),
                    self._p(inner.probs, f32), junk, junk, Int32(inner.M), CUstream(stream))
        # The mix kernel reads raw history and current with those probabilities to normalize, mix and add residual.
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
    nvec = HIDDEN_DIM // (threads * vec)
    warps = threads // 32
    slots = S + R
    smem_bytes = 2 * S * HIDDEN_DIM * 2 + warps * slots * 4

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
        sX = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((2 * S, HIDDEN_DIM), order=(1, 0)),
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
            nrow = min_i32(row + gx, M - 1)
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
                                   reduction_profile=0), ADD, threads_in_group=32)
            cute.arch.barrier()
            inv = []
            for i in cutlass.range_constexpr(S):
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, i]
                inv.append(cute.math.rsqrt(
                    cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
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
                                     reduction_profile=0), ADD, threads_in_group=32)
            cute.arch.barrier()
            io = []
            for r in cutlass.range_constexpr(R):
                v = Float32(0.0)
                if lane < warps:
                    v = sRed[lane, S + r]
                io.append(cute.math.rsqrt(
                    cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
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
        tl_shape = (1, HIDDEN_DIM)
        W = S * R
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        mSc = cute.make_tensor(scp, cute.make_layout((M, W), stride=(W, 1)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        rs = HIDDEN_DIM if row_stride is None else row_stride
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, HIDDEN_DIM), stride=(rs, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, HIDDEN_DIM), stride=(rs, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, HIDDEN_DIM), stride=(rs, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, HIDDEN_DIM), stride=(rs, 1)))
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
    nvec = HIDDEN_DIM // (threads * vec)
    warps = threads // 32
    slots = S + R
    smem_bytes = S * HIDDEN_DIM * 2 + warps * slots * 4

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
        sX = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((S, HIDDEN_DIM), order=(1, 0)),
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
                               reduction_profile=0), ADD, threads_in_group=32)
        cute.arch.barrier()
        inv = []
        for i in cutlass.range_constexpr(S):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, i]
            inv.append(cute.math.rsqrt(
                cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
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
                                 reduction_profile=0), ADD, threads_in_group=32)
        cute.arch.barrier()
        io = []
        for r in cutlass.range_constexpr(R):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + r]
            io.append(cute.math.rsqrt(
                cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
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
        tl_shape = (1, HIDDEN_DIM)
        W = S * R
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        mSc = cute.make_tensor(scp, cute.make_layout((M, W), stride=(W, 1)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        rs = HIDDEN_DIM if row_stride is None else row_stride
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, HIDDEN_DIM), stride=(rs, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, HIDDEN_DIM), stride=(rs, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, HIDDEN_DIM), stride=(rs, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, HIDDEN_DIM), stride=(rs, 1)))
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
    nvec = HIDDEN_DIM // (threads * vec)
    warps = threads // 32
    slots = S + R
    smem_bytes = S * HIDDEN_DIM * 2 + warps * slots * 4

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
        sX0 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, HIDDEN_DIM), order=(1, 0)),
                                   byte_alignment=16)
        sXc = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, HIDDEN_DIM), order=(1, 0)),
                                   byte_alignment=16)
        if cutlass.const_expr(S > 2):
            sX1 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, HIDDEN_DIM), order=(1, 0)),
                                       byte_alignment=16)
        if cutlass.const_expr(S > 3):
            sX2 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, HIDDEN_DIM), order=(1, 0)),
                                       byte_alignment=16)
        if cutlass.const_expr(S > 4):
            sX3 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, HIDDEN_DIM), order=(1, 0)),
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
            ADD, threads_in_group=32)
        if cutlass.const_expr(S > 2):
            fr1 = cute.make_fragment_like(thr.partition_S(sX1))
            cute.copy(catom, thr.partition_S(sX1), fr1)
            x1 = fr1.load().to(Float32)
            sRed[warp, 1] = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=32)
        if cutlass.const_expr(S > 3):
            fr2 = cute.make_fragment_like(thr.partition_S(sX2))
            cute.copy(catom, thr.partition_S(sX2), fr2)
            x2 = fr2.load().to(Float32)
            sRed[warp, 2] = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=32)
        if cutlass.const_expr(S > 4):
            fr3 = cute.make_fragment_like(thr.partition_S(sX3))
            cute.copy(catom, thr.partition_S(sX3), fr3)
            x3 = fr3.load().to(Float32)
            sRed[warp, 3] = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=32)
        frc = cute.make_fragment_like(thr.partition_S(sXc))
        cute.copy(catom, thr.partition_S(sXc), frc)
        xc = frc.load().to(Float32)
        sRed[warp, S - 1] = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=32)
        cute.arch.barrier()
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, 0]
        inv0 = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                               fastmath=True)
        inv1 = Float32(0.0)
        inv2 = Float32(0.0)
        inv3 = Float32(0.0)
        if cutlass.const_expr(S > 2):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 1]
            inv1 = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                                   fastmath=True)
        if cutlass.const_expr(S > 3):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 2]
            inv2 = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                                   fastmath=True)
        if cutlass.const_expr(S > 4):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, 3]
            inv3 = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                                   fastmath=True)
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S - 1]
        invc = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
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
        v = Float32(0.0)
        if lane < warps:
            v = sRed[lane, S]
        io0 = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                              fastmath=True)
        if cutlass.const_expr(R > 1):
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + 1]
            io1 = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                                  fastmath=True)
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + 2]
            io2 = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
                                  fastmath=True)
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + 3]
            io3 = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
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
        tl_shape = (1, HIDDEN_DIM)
        W = S * R
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        mSc = cute.make_tensor(scp, cute.make_layout((M, W), stride=(W, 1)))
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


def _lg4_make_mix_v2(S, R, threads=512):
    """State-F ``_make_mix`` with warp-distributed final reductions."""
    vec = 8
    nvec = HIDDEN_DIM // (threads * vec)
    warps = threads // 32
    slots = S + R
    inv_slots = ((slots + 3) // 4) * 4
    # The smem allocator rounds every buffer up to 16 B; keep headroom so the
    # launch never under-requests (notes/iter3-ordinary.md section 2).
    smem_bytes = S * HIDDEN_DIM * 2 + warps * slots * 4 + inv_slots * 4 + 256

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
        sX0 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, HIDDEN_DIM), order=(1, 0)),
                                   byte_alignment=16)
        sXc = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, HIDDEN_DIM), order=(1, 0)),
                                   byte_alignment=16)
        if cutlass.const_expr(S > 2):
            sX1 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, HIDDEN_DIM), order=(1, 0)),
                                       byte_alignment=16)
        if cutlass.const_expr(S > 3):
            sX2 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, HIDDEN_DIM), order=(1, 0)),
                                       byte_alignment=16)
        if cutlass.const_expr(S > 4):
            sX3 = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((1, HIDDEN_DIM), order=(1, 0)),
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
            ADD, threads_in_group=32)
        if cutlass.const_expr(S > 2):
            fr1 = cute.make_fragment_like(thr.partition_S(sX1))
            cute.copy(catom, thr.partition_S(sX1), fr1)
            x1 = fr1.load().to(Float32)
            sRed[warp, 1] = cute.arch.warp_reduction(
                (x1 * x1).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=32)
        if cutlass.const_expr(S > 3):
            fr2 = cute.make_fragment_like(thr.partition_S(sX2))
            cute.copy(catom, thr.partition_S(sX2), fr2)
            x2 = fr2.load().to(Float32)
            sRed[warp, 2] = cute.arch.warp_reduction(
                (x2 * x2).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=32)
        if cutlass.const_expr(S > 4):
            fr3 = cute.make_fragment_like(thr.partition_S(sX3))
            cute.copy(catom, thr.partition_S(sX3), fr3)
            x3 = fr3.load().to(Float32)
            sRed[warp, 3] = cute.arch.warp_reduction(
                (x3 * x3).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
                ADD, threads_in_group=32)
        frc = cute.make_fragment_like(thr.partition_S(sXc))
        cute.copy(catom, thr.partition_S(sXc), frc)
        xc = frc.load().to(Float32)
        sRed[warp, S - 1] = cute.arch.warp_reduction(
            (xc * xc).reduce(cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0),
            ADD, threads_in_group=32)
        cute.arch.barrier()
        # warp i finishes source i's inverse, one broadcast instead of S
        # redundant cross-warp reductions in every warp.
        if warp < S:
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, warp]
            r = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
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
        # warp r finishes role r's output inverse.
        if warp < R:
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + warp]
            r = cute.math.rsqrt(cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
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
        tl_shape = (1, HIDDEN_DIM)
        W = S * R
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        mSc = cute.make_tensor(scp, cute.make_layout((M, W), stride=(W, 1)))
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
    nvec = HIDDEN_DIM // (threads * vec)
    warps = threads // 32
    slots = S + R
    inv_slots = ((slots + 3) // 4) * 4
    smem_bytes = S * HIDDEN_DIM * 2 + warps * slots * 4 + inv_slots * 4 + 256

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
        sX = smem.allocate_tensor(BFloat16, cute.make_ordered_layout((S, HIDDEN_DIM), order=(1, 0)),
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
                               reduction_profile=0), ADD, threads_in_group=32)
        cute.arch.barrier()
        # warp i finishes source i's inverse, one broadcast instead of S
        # redundant cross-warp reductions in every warp (ord9 schedule).
        if warp < S:
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, warp]
            iv = cute.math.rsqrt(
                cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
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
                                 reduction_profile=0), ADD, threads_in_group=32)
        cute.arch.barrier()
        # warp r finishes role r's output inverse.
        if warp < R:
            v = Float32(0.0)
            if lane < warps:
                v = sRed[lane, S + warp]
            iov = cute.math.rsqrt(
                cute.arch.warp_reduction(v, ADD, threads_in_group=32) / HIDDEN_DIM + DEFAULT_EPS,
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
        tl_shape = (1, HIDDEN_DIM)
        W = S * R
        history_0 = cute.make_tensor(h0p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_1 = cute.make_tensor(h1p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_2 = cute.make_tensor(h2p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        history_3 = cute.make_tensor(h3p, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        current_tensor = cute.make_tensor(curp, cute.make_layout((M, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        mSc = cute.make_tensor(scp, cute.make_layout((M, W), stride=(W, 1)))
        source_gain = cute.make_tensor(gsp, cute.make_layout((1, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        post_gain = cute.make_tensor(gpp, cute.make_layout((R, HIDDEN_DIM), stride=(HIDDEN_DIM, 1)))
        rs = HIDDEN_DIM
        output_0 = cute.make_tensor(o0p, cute.make_layout((M, HIDDEN_DIM), stride=(rs, 1)))
        output_1 = cute.make_tensor(o1p, cute.make_layout((M, HIDDEN_DIM), stride=(rs, 1)))
        output_2 = cute.make_tensor(o2p, cute.make_layout((M, HIDDEN_DIM), stride=(rs, 1)))
        output_3 = cute.make_tensor(o3p, cute.make_layout((M, HIDDEN_DIM), stride=(rs, 1)))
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


class LargeRowInnerPlan:
    """Prepared large-row Self-MUDD execution plan (fused ``M <= 512``, two-
    phase ``router5`` for ``M=512, S=5, R=4``, or mix + Triton router)."""

    def __init__(self, current, history, weights, clock, *, compile_mix: bool = True):
        roles, sources = weights['static_weight'].shape
        self.R, self.S = int(roles), int(sources)
        self.x = current.contiguous().view(-1, HIDDEN_DIM)
        self.M = self.x.shape[0]
        self.W = self.R * self.S
        dev = self.x.device
        hist = [h.contiguous().view(-1, HIDDEN_DIM) for h in history]
        if len(hist) != self.S - 1:
            raise ValueError('history length does not match source count')
        self.hs = hist + [self.x] * (4 - len(hist))
        self._twophase = (self.R, self.S) == (4, 5) and self.M == 512
        self.fused_max_rows = 128 if self._twophase else _FUSED_MAX_M
        self.probs = torch.empty((self.M, self.W), dtype=torch.float32, device=dev)
        self._probs_flat = self.probs.view(-1)
        self.outs = [torch.empty_like(self.x) for _ in range(self.R)]
        self.out4 = self.outs + [self.outs[0]] * (4 - self.R)
        self.gs = weights['source_gain'].contiguous().view(1, HIDDEN_DIM)
        self.gp = weights['post_gain'].contiguous().view(self.R, HIDDEN_DIM)
        self.rn = weights['router_norm'].contiguous()
        self.grn = weights['router_gain'].contiguous().view(1, HIDDEN_DIM)
        self.w1 = weights['router_w1'].contiguous()
        self.w2 = weights['router_w2'].contiguous()
        self.st = weights['static_weight'].contiguous()
        self.w2flat = self.w2.view(-1)
        self.stflat = self.st.view(-1)
        self.mix = None
        self.mix_kind = None
        self.pipe_ctas = None
        self.fused = None
        self._r5 = None
        if compile_mix:
            if self.M > self.fused_max_rows:
                self._select_mix()
                if self._twophase:
                    self._r5 = get_router5(self.S, self.R, _R5_THREADS, _R5_BM)
            else:
                self.fused = select_fused_kernel(self.M, self.S, self.R)
        self._ptr = {}
        self._current = current
        self._clock = clock

    def _select_mix(self) -> None:
        key = (self.S, self.R)
        if key in _LG4_MIX_V2:
            self.mix_kind = 'base'
            self.mix = _lg4_get_mix_v2(self.S, self.R, _lg4_v2_threads(self.S, self.R))
        elif key in _LG4_MIX_LEAN_V2:
            self.mix_kind = 'lean'
            self.mix = _lg4_get_mix_lean_v2(self.S, self.R, _lg4_lean_threads(self.S, self.R))
        elif key in _LG4_MIX_256:
            self.mix_kind = 'base'
            self.mix = _cute_get_mix(self.S, self.R, 256)
        else:
            kind = _cute_mix_kind(self.S, self.R)
            self.mix_kind = kind
            if kind == 'pipe':
                self.mix = _cute_get_mix_pipe(self.S, self.R, _cute_MIX_THREADS)
                self.pipe_ctas = min(_cute_pipe_ctas(), self.M)
            elif kind == 'lean':
                self.mix = _cute_get_mix_lean(self.S, self.R, _cute_MIX_THREADS)
            else:
                self.mix = _cute_get_mix(self.S, self.R, _cute_MIX_THREADS)

    def _p(self, t, dt):
        key = (id(t), dt)
        if key not in self._ptr:
            self._ptr[key] = make_ptr(dt, t.data_ptr())
        return self._ptr[key]

    def __call__(self):
        from cuda.bindings.driver import CUstream

        bf, f32 = BFloat16, Float32
        stream = torch.cuda.current_stream().cuda_stream
        S, R, W, M = self.S, self.R, self.W, self.M
        if self.fused is not None:
            self.fused(
                self._p(self.hs[0], bf), self._p(self.hs[1], bf),
                self._p(self.hs[2], bf), self._p(self.hs[3], bf),
                self._p(self.x, bf), self._p(self.grn, bf), self._p(self.w1, bf),
                self._p(self.w2flat, bf), self._p(self.stflat, bf),
                self._p(self.gs, bf), self._p(self.gp, bf),
                self._p(self.out4[0], bf), self._p(self.out4[1], bf),
                self._p(self.out4[2], bf), self._p(self.out4[3], bf),
                Int32(M), CUstream(stream),
            )
            return tuple(o.view_as(self._current) for o in self.out4)
        if self._twophase:
            self._r5(
                self._p(self.x, bf), self._p(self.grn, bf),
                self._p(self.w1, bf), self._p(self.w2flat, bf),
                self._p(self.stflat, bf), self._p(self._probs_flat, f32),
                Int32(M), CUstream(stream),
            )
        else:
            _cute_router_kernel[(triton.cdiv(M, _CUTE_ROUTER_BM),)](
                self.x, self.rn, self.w1, self.w2, self.st, self.probs, M,
                S=S, R=R, W=W, BM=_CUTE_ROUTER_BM, BK=256, BN=16 if W <= 16 else 32,
                num_warps=4, num_stages=3,
            )
        args = (
            self._p(self.hs[0], bf), self._p(self.hs[1], bf),
            self._p(self.hs[2], bf), self._p(self.hs[3], bf),
            self._p(self.x, bf), self._p(self.probs, f32),
            self._p(self.gs, bf), self._p(self.gp, bf),
            self._p(self.out4[0], bf), self._p(self.out4[1], bf),
            self._p(self.out4[2], bf), self._p(self.out4[3], bf),
        )
        if self.mix_kind == 'pipe':
            self.mix(*args, Int32(M), Int32(self.pipe_ctas), CUstream(stream))
        else:
            self.mix(*args, Int32(M), CUstream(stream))
        return tuple(o.view_as(self._current) for o in self.out4)
