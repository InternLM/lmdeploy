# Copyright (c) OpenMMLab. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Source: vLLM Qwen4 release f247de72ba79b767ef778ec3b8ae042f77f56c13
"""Adapted from
vllm/model_executor/kernels/linear/cute_dsl/_ll_bf16_dotprod.py.

Fuses the Qwen4Exp mHC SiLU epilogue (SiLU(x/HC) on columns < rank, passthrough elsewhere, with the production bf16
rounding boundary) into the FMA kernel. Output is bf16 instead of fp32.
"""

import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream
from cutlass import const_expr


def _sigmoid_f32(x):
    return cute.math.rcp(1.0 + cute.math.exp(-x), approx=True)


class HcDownSiluFma:
    """BF16 GEMM kernel based on CTA-local FMA dot products, with the mHC SiLU
    epilogue fused into the final store.

    Computes C[M, N] = A[M, K] @ B[N, K]^T for bf16 inputs, rounds the fp32
    accumulator to bf16 (production rounding boundary), then applies
    SiLU(x/HC) to columns < `rank` and passes columns >= `rank` through.
    Output is bf16 [M, N].

    See the base class docstring in
    vllm/model_executor/kernels/linear/cute_dsl/_ll_bf16_dotprod.py for the
    GEMM structure; only the epilogue differs. The compile key is
    `(M, K, threadblock_size, rank, hc)`.
    """

    def __init__(
        self,
        k: int,
        threadblock_size: int = 128,
        main_vec_width: int = 8,
        prefetch_weights: bool = False,
        rank: int = 256,
        hc: int = 4,
    ):
        vector_tile = threadblock_size * main_vec_width
        if k % vector_tile != 0:
            raise ValueError('Qwen4 HC down projections need complete vector tiles.')
        self.threadblock_size = threadblock_size
        self.main_vec_width = main_vec_width
        self.prefetch_weights = prefetch_weights
        self.rank = rank
        self.hc = hc
        self.num_warps = threadblock_size // cute.arch.WARP_SIZE
        self.main_tiles = k // vector_tile
        self.main_prefetch_tiles = min(self.main_tiles, 8)

    @cute.jit
    def _vector_fma(
        self,
        acc: cute.Tensor,
        tA: cute.Tensor,
        tB: cute.Tensor,
        M: cutlass.Constexpr,
        num_tiles: cutlass.Constexpr,
    ):
        for tile in cutlass.range_constexpr(num_tiles):
            bt = tB[None, tile]
            br = cute.make_rmem_tensor_like(bt)
            cute.autovec_copy(bt, br)
            br_f32 = br.load().to(cutlass.Float32)

            for m in cutlass.range_constexpr(M):
                at = tA[m, None, tile]
                ar = cute.make_rmem_tensor_like(at)
                cute.autovec_copy(at, ar)
                vec_width: cutlass.Constexpr = cute.size(ar)
                for v in cutlass.range_constexpr(vec_width):
                    acc[m] = acc[m] + ar[v].to(cutlass.Float32) * br_f32[v]

    @cute.jit
    def _vector_fma_prefetched(
        self,
        acc: cute.Tensor,
        tA: cute.Tensor,
        tB: cute.Tensor,
        rB: cute.Tensor,
        M: cutlass.Constexpr,
        num_tiles: cutlass.Constexpr,
        prefetch_tiles: cutlass.Constexpr,
    ):
        for tile in cutlass.range_constexpr(num_tiles):
            if const_expr(tile < prefetch_tiles):
                br_f32 = rB[tile, None].load().to(cutlass.Float32)
            else:
                bt = tB[None, tile]
                br = cute.make_rmem_tensor_like(bt)
                cute.autovec_copy(bt, br)
                br_f32 = br.load().to(cutlass.Float32)
            for m in cutlass.range_constexpr(M):
                at = tA[m, None, tile]
                ar = cute.make_rmem_tensor_like(at)
                cute.autovec_copy(at, ar)
                vec_width: cutlass.Constexpr = cute.size(ar)
                for v in cutlass.range_constexpr(vec_width):
                    acc[m] = acc[m] + ar[v].to(cutlass.Float32) * br_f32[v]

    def _make_thread_vector_slice(
        self,
        gA_vec: cute.Tensor,
        gB_vec: cute.Tensor,
        tidx: cutlass.Int32,
        n_idx: cutlass.Int32,
        threadblock_size: cutlass.Constexpr,
    ):
        # (M/N, K_TILE, K_LANE, K_VEC); tidx selects K_LANE.
        tA = cute.logical_divide(gA_vec, (None, (None, threadblock_size)))
        tB = cute.logical_divide(gB_vec, (None, (None, threadblock_size)))
        return tA[None, (None, (tidx, None))], tB[n_idx, (None, (tidx, None))]

    @cute.jit
    def __call__(
        self,
        gA: cute.Tensor,
        gB: cute.Tensor,
        gC: cute.Tensor,
        M: cutlass.Constexpr,
        K_dim: cutlass.Constexpr,
        N_dim: cutlass.Int32,
        stream: CUstream,
    ):
        self.kernel(
            gA,
            gB,
            gC,
            M,
            self.main_vec_width,
            self.threadblock_size,
            self.num_warps,
            K_dim,
            self.main_tiles,
            self.rank,
            self.hc,
        ).launch(
            grid=[N_dim, 1, 1],
            block=[self.threadblock_size, 1, 1],
            smem=M * 4 * self.num_warps,
            stream=stream,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        gA: cute.Tensor,
        gB: cute.Tensor,
        gC: cute.Tensor,
        M: cutlass.Constexpr,
        main_vec_width: cutlass.Constexpr,
        threadblock_size: cutlass.Constexpr,
        num_warps: cutlass.Constexpr,
        k_extent: cutlass.Constexpr,
        main_tiles: cutlass.Constexpr,
        rank: cutlass.Constexpr,
        hc: cutlass.Constexpr,
    ):
        """Compute one output column per CTA across all token rows.

        Each thread accumulates vectorized K fragments in FP32 per token. Warp partials are folded in shared memory
        before the thread-zero epilogue writes the output column.
        """
        tidx, _, _ = cute.arch.thread_idx()
        n_idx, _, _ = cute.arch.block_idx()
        wid = cute.arch.warp_idx()

        # One FP32 accumulator per token.
        acc = cute.make_rmem_tensor((M,), cutlass.Float32)
        acc.fill(0.0)

        gA_main = cute.local_tile(gA, (cute.size(gA, mode=[0]), k_extent), (0, 0))
        gB_main = cute.local_tile(gB, (cute.size(gB, mode=[0]), k_extent), (0, 0))
        gA_vec = cute.logical_divide(gA_main, (None, main_vec_width))
        gB_vec = cute.logical_divide(gB_main, (None, main_vec_width))
        tA, tB = self._make_thread_vector_slice(gA_vec, gB_vec, tidx, n_idx, threadblock_size)
        if const_expr(self.prefetch_weights):
            prefetch_tiles: cutlass.Constexpr = self.main_prefetch_tiles
            prefetched_b = cute.make_rmem_tensor(
                cute.make_layout((prefetch_tiles, main_vec_width), stride=(main_vec_width, 1)),
                cutlass.BFloat16,
            )
            for tile in cutlass.range_constexpr(prefetch_tiles):
                cute.autovec_copy(tB[None, tile], prefetched_b[tile, None])
            self._vector_fma_prefetched(acc, tA, tB, prefetched_b, M, main_tiles, prefetch_tiles)
        else:
            self._vector_fma(acc, tA, tB, M, main_tiles)

        # Intra-warp shuffle reduction
        for m in cutlass.range_constexpr(M):
            acc[m] = cute.arch.warp_reduction_sum(acc[m])

        # Cross-warp reduction via shared memory
        smem_red_layout = cute.make_layout((M, num_warps), stride=(num_warps, 1))
        smem = cutlass.utils.SmemAllocator()
        sm = smem.allocate_tensor(cutlass.Float32, smem_red_layout, byte_alignment=16)
        with cute.arch.elect_one():
            for m in cutlass.range_constexpr(M):
                sm[m, wid] = acc[m]

        # Final reduction, fused mHC SiLU epilogue, and output.
        cute.arch.sync_threads()
        if tidx == 0:
            for m in cutlass.range_constexpr(M):
                partials = sm[m, None].load()
                total = cutlass.Float32(
                    partials.reduce(
                        cute.ReductionOp.ADD,
                        init_val=cutlass.Float32(0.0),
                        reduction_profile=0,
                    )
                )
                # Production rounding boundary: GEMM output is materialized as
                # bf16 before _hc_silu_kernel reads it.
                x_bf16 = total.to(cutlass.BFloat16)
                if n_idx < rank:
                    z = x_bf16.to(cutlass.Float32) * (1.0 / hc)
                    gC[m, n_idx] = (z * _sigmoid_f32(z)).to(cutlass.BFloat16)
                else:
                    gC[m, n_idx] = x_bf16
