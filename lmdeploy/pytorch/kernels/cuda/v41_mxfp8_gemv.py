# Copyright (c) OpenMMLab. All rights reserved.
# Adapted from vLLM's SM80/SM90 CuTe DSL MXFP8 GEMV kernel (Apache-2.0).
"""SM80/SM90 CuTe DSL BF16-MMA small-M MXFP8 GEMV and grouped ``wo_a`` BMM.

Computes ``y = x @ dequant(W)^T`` (BF16 in/out, FP32 accumulation) for
block-32 UE8M0 FP8 (E4M3) weights without reading a BF16 weight copy:

- Dense linear (``num_groups = 1``): ``x [M, K]``, ``W [N, K]`` packed to
  ``[N // 16, K // 32, 512]`` uint8 + ``[N // 32, K // 32]`` int32 BF16x2
  factors ``(code + 120) * 0x00800080``.
- Grouped ``wo_a`` BMM (``num_groups >= 1``, e.g. ``1`` for TP8, ``2`` for
  TP4, ``8`` for DP8): single-launch 3D grid over ``(row_blocks, splits, G)``
  reading ``x [T, G, K]`` and writing ``out [T, G, R]`` with zero transpose.

Hard mathematical guard: ``MAX_SCALE_CODE = 134`` (scales up to ``2^7``),
because the combined BF16 factor ``2^(s - 7)`` has exponent field ``s + 120``
which overflows to Inf/NaN at ``s = 135``. Any weight with scale code > 134,
non-power-of-2 float32 scales, or unaligned shape returns ``None`` from
``pack_*`` so callers fall back cleanly to BF16 cuBLAS (never clamping).
"""

import functools
import os
from dataclasses import dataclass
from typing import Any

import torch

from lmdeploy.pytorch import envs
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')

_ENV_ENABLE = 'LMDEPLOY_V41_FP8_B32_GEMV'
_ENV_MAX_M = 'LMDEPLOY_V41_MXFP8_GEMV_MAX_M'
_FALSE_VALUES = frozenset(('0', 'false', 'no', 'off', ''))

TILE_ROWS = 16  # Weight rows per mma.sync.m16n8k16 tile (its M)
GROUP = 32  # Columns per UE8M0 scale block and packed weight block
BLOCK_BYTES = TILE_ROWS * GROUP  # 512 bytes per (16 x 32) block
LANE_BYTES = BLOCK_BYTES // 32  # 16 bytes per warp lane
X_TILE = 8  # Input rows per MMA tile (its N)
MAX_ROWS = 48  # Maximum M supported by the CuTe kernel (6 x 8 tiles)
DEFAULT_MAX_M = 32  # Dense GEMV dispatch ceiling (H200 cold-L2 CG crossover vs BF16 cuBLAS)
WO_A_SMALL_G_MAX_M = 48  # TP8 (G=1) and TP4 (G=2)
WO_A_LARGE_G_MAX_M = 32  # DP8 (G=8)
WO_A_DEFAULT_MAX_M = WO_A_SMALL_G_MAX_M
V41_WO_A_FP8_MAX_TOKENS = WO_A_SMALL_G_MAX_M
DENSE_SMALL_SHAPE_MAX_ELEMS = 3_500_000
DENSE_SMALL_SHAPE_MAX_M = 48
DENSE_LARGE_SHAPE_MIN_ELEMS = 20_000_000
DENSE_LARGE_SHAPE_MAX_M = 16
# Largest UE8M0 byte whose combined BF16 factor 2^(s - 7) stays finite normal.
MAX_SCALE_CODE = 134
COUNTERS = 4096
WEIGHT_COPY = 'cp.async.cg.shared.global'
NEGATIVE_ZERO_BF16X2 = 0x80008000

# Cost model constants (fitted to DeepSeek-V4.1 shapes).
_X_COST = 1.0
_SPLIT_COST = 32 << 10
_BLOCK_COST = 2 << 10
_MAX_SPLIT_READ = 96 << 10

_CUTE_RUNTIME: dict[str, Any] | None = None
_CUTE_AVAILABLE: bool | None = None


@dataclass(frozen=True)
class GemvConfig:
    """CTA work split: ``warps_n x warps_k`` warps per CTA, each doing ``groups`` 32-col blocks."""

    warps_n: int
    warps_k: int
    groups: int

    def splits(self, k: int) -> int:
        """Compute the number of K-dimension reduction splits for this GEMV
        config."""
        return k // GROUP // (self.warps_k * self.groups)


def is_cute_mxfp8_gemv_enabled() -> bool:
    """Whether the small-M block-32 FP8 GEMV fast path is enabled."""
    raw = os.environ.get(_ENV_ENABLE)
    if raw is not None:
        return raw.strip().lower() not in _FALSE_VALUES
    return bool(getattr(envs, 'v41_fp8_b32_gemv', True))


def get_cute_mxfp8_gemv_max_m(default: int = DEFAULT_MAX_M) -> int:
    """Resolve the active M dispatch ceiling (capped at ``MAX_ROWS``)."""
    raw = os.environ.get(_ENV_MAX_M)
    if raw is not None and raw.strip():
        try:
            val = int(raw.strip())
            return max(0, min(MAX_ROWS, val))
        except ValueError:
            pass
    return default


def get_wo_a_fp8_max_tokens(num_groups: int = 1) -> int:
    """Resolve the grouped crossover with the common GEMV override."""
    default = WO_A_SMALL_G_MAX_M if int(num_groups) <= 2 else WO_A_LARGE_G_MAX_M
    return get_cute_mxfp8_gemv_max_m(default)


def get_dense_mxfp8_gemv_max_m(n: int, k: int) -> int:
    """Resolve the dense crossover from the local weight size."""
    elems = int(n) * int(k)
    if elems <= DENSE_SMALL_SHAPE_MAX_ELEMS:
        default = DENSE_SMALL_SHAPE_MAX_M
    elif elems >= DENSE_LARGE_SHAPE_MIN_ELEMS:
        default = DENSE_LARGE_SHAPE_MAX_M
    else:
        default = DEFAULT_MAX_M
    return get_cute_mxfp8_gemv_max_m(default)


def _ensure_cute_runtime() -> dict[str, Any] | None:
    """Lazily import CUTLASS CuTe DSL and build PTX/kernel helpers once."""
    global _CUTE_RUNTIME, _CUTE_AVAILABLE
    if _CUTE_AVAILABLE is not None:
        return _CUTE_RUNTIME

    try:
        import cuda.bindings.driver as cuda_drv
        import cutlass
        import cutlass.cute as cute
        from cutlass import Float32, Int32, Int64, Uint32
        from cutlass._mlir.dialects import llvm
        from cutlass.cute.runtime import make_fake_stream
        from cutlass.cutlass_dsl import T, dsl_user_op

        try:
            from cutlass.memory import SmemAllocator
        except Exception:
            SmemAllocator = cutlass.utils.SmemAllocator
    except Exception as exc:
        logger.debug('CuTe DSL MXFP8 GEMV unavailable (%s); falling back.', exc)
        _CUTE_AVAILABLE = False
        _CUTE_RUNTIME = None
        return None

    def _asm(result, operands, text, constraints, side_effects, loc, ip):
        return llvm.inline_asm(
            result,
            operands,
            text,
            constraints,
            has_side_effects=side_effects,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    def _words(loaded, count: int, kind, wrap, loc, ip) -> list:
        return [wrap(llvm.extractvalue(kind, loaded, [i], loc=loc, ip=ip)) for i in range(count)]

    @dsl_user_op
    def fence_gpu(*, loc=None, ip=None) -> None:
        _asm(None, [], 'fence.acq_rel.gpu;', '', True, loc, ip)

    @dsl_user_op
    def ticket(address: Int64, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Int64(address).ir_value(loc=loc, ip=ip), Uint32(1).ir_value(loc=loc, ip=ip)],
                'atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;',
                '=r,l,r',
                True,
                loc,
                ip,
            )
        )

    @dsl_user_op
    def store_u32(address: Int64, value: Uint32, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int64(address).ir_value(loc=loc, ip=ip), Uint32(value).ir_value(loc=loc, ip=ip)],
            'st.global.u32 [$0], $1;',
            'l,r',
            True,
            loc,
            ip,
        )

    @dsl_user_op
    def fma_bf16x2(a: Uint32, b: Uint32, c: Uint32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [
                    Uint32(a).ir_value(loc=loc, ip=ip),
                    Uint32(b).ir_value(loc=loc, ip=ip),
                    Uint32(c).ir_value(loc=loc, ip=ip),
                ],
                'fma.rn.bf16x2 $0, $1, $2, $3;',
                '=r,r,r,r',
                False,
                loc,
                ip,
            )
        )

    @dsl_user_op
    def fp32x2_to_bf16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
                'cvt.rn.bf16x2.f32 $0, $2, $1;',
                '=r,f,f',
                False,
                loc,
                ip,
            )
        )

    @dsl_user_op
    def copy_async_weights(shared: Int32, address: Int64, *, loc=None, ip=None):
        _asm(
            None,
            [Int32(shared).ir_value(loc=loc, ip=ip), Int64(address).ir_value(loc=loc, ip=ip)],
            f'{WEIGHT_COPY} [$0], [$1], 16;',
            'r,l',
            True,
            loc,
            ip,
        )

    @dsl_user_op
    def copy_async_word(shared: Int32, address: Int64, *, loc=None, ip=None):
        _asm(
            None,
            [Int32(shared).ir_value(loc=loc, ip=ip), Int64(address).ir_value(loc=loc, ip=ip)],
            'cp.async.ca.shared.global [$0], [$1], 4;',
            'r,l',
            True,
            loc,
            ip,
        )

    @dsl_user_op
    def load_shared_word(shared: Int32, *, loc=None, ip=None) -> Uint32:
        return Uint32(
            _asm(
                T.i32(),
                [Int32(shared).ir_value(loc=loc, ip=ip)],
                'ld.shared.u32 $0, [$1];',
                '=r,r',
                True,
                loc,
                ip,
            )
        )

    @dsl_user_op
    def copy_async(shared: Int32, address: Int64, size: Int32, *, loc=None, ip=None):
        _asm(
            None,
            [
                Int32(shared).ir_value(loc=loc, ip=ip),
                Int64(address).ir_value(loc=loc, ip=ip),
                Int32(size).ir_value(loc=loc, ip=ip),
            ],
            'cp.async.cg.shared.global [$0], [$1], 16, $2;',
            'r,l,r',
            True,
            loc,
            ip,
        )

    @dsl_user_op
    def load_shared(shared: Int32, *, loc=None, ip=None) -> list:
        loaded = _asm(
            llvm.StructType.get_literal([T.i32()] * 4),
            [Int32(shared).ir_value(loc=loc, ip=ip)],
            'ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];',
            '=r,=r,=r,=r,r',
            True,
            loc,
            ip,
        )
        return _words(loaded, 4, T.i32(), Uint32, loc, ip)

    @dsl_user_op
    def mma_bf16(c: list, a: list, b: list, *, loc=None, ip=None) -> list:
        loaded = _asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [Uint32(v).ir_value(loc=loc, ip=ip) for v in (*a, *b)]
            + [Float32(v).ir_value(loc=loc, ip=ip) for v in c],
            'mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 '
            '{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};',
            '=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f',
            False,
            loc,
            ip,
        )
        return _words(loaded, 4, T.f32(), Float32, loc, ip)

    @dsl_user_op
    def load_partials(address: Int64, *, loc=None, ip=None) -> list:
        loaded = _asm(
            llvm.StructType.get_literal([T.f32()] * 4),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            'ld.global.cg.v4.f32 {$0, $1, $2, $3}, [$4];',
            '=f,=f,=f,=f,l',
            True,
            loc,
            ip,
        )
        return _words(loaded, 4, T.f32(), Float32, loc, ip)

    @dsl_user_op
    def store_partials(address: Int64, values: list, *, loc=None, ip=None) -> None:
        _asm(
            None,
            [Int64(address).ir_value(loc=loc, ip=ip)] + [Float32(v).ir_value(loc=loc, ip=ip) for v in values],
            'st.global.v4.f32 [$0], {$1, $2, $3, $4};',
            'l,f,f,f,f',
            True,
            loc,
            ip,
        )

    @dsl_user_op
    def store_pair(address: Int64, low: Uint32, high: Uint32, *, loc=None, ip=None):
        _asm(
            None,
            [
                Int64(address).ir_value(loc=loc, ip=ip),
                Uint32(low).ir_value(loc=loc, ip=ip),
                Uint32(high).ir_value(loc=loc, ip=ip),
            ],
            'st.global.v2.u32 [$0], {$1, $2};',
            'l,r,r',
            True,
            loc,
            ip,
        )

    @cute.jit
    def decode_pairs(word: Uint32, scale: Uint32) -> tuple:
        even = ((word << 8) & 0x80008000) | ((word << 4) & 0x07F007F0)
        odd = (word & 0x80008000) | ((word >> 4) & 0x07F007F0)
        neg_zero = Uint32(NEGATIVE_ZERO_BF16X2)
        return (
            fma_bf16x2(even, scale, neg_zero),
            fma_bf16x2(odd, scale, neg_zero),
        )

    class Mxfp8Gemv:
        """Grouped or single-group ``y = x @ dequant(W)^T`` for ``x_tiles * 8``
        rows."""

        def __init__(self, n: int, k: int, x_tiles: int, config: GemvConfig, num_groups: int = 1):
            assert n % TILE_ROWS == 0 and k % GROUP == 0
            assert 1 <= x_tiles <= MAX_ROWS // X_TILE
            assert num_groups >= 1
            self.n = n
            self.k = k
            self.x_tiles = x_tiles
            self.num_groups = num_groups
            self.warps_n = config.warps_n
            self.warps_k = config.warps_k
            self.groups = config.groups
            assert (n // TILE_ROWS) % self.warps_n == 0
            self.cta_groups = self.warps_k * self.groups
            assert (k // GROUP) % self.cta_groups == 0
            self.splits = config.splits(k)
            self.row_blocks = n // TILE_ROWS // self.warps_n
            self.threads = 32 * self.warps_n * self.warps_k
            self.cta_rows = TILE_ROWS * self.warps_n
            self.cta_cols = GROUP * self.cta_groups
            self.x_rows = X_TILE * x_tiles
            # Per-group byte strides for grouped BMM (num_groups > 1).
            self.group_weight_bytes = (n // TILE_ROWS) * (k // GROUP) * BLOCK_BYTES
            self.group_scale_bytes = (n // GROUP) * (k // GROUP) * 4
            self.group_partials_bytes = (self.splits * self.x_rows * self.n * 4) if self.splits > 1 else 0
            words = self.cta_cols // 2
            self.row_words = words if words % 32 == 16 else words + 16
            self.x_words = self.x_rows * self.row_words
            self.w_words = (self.threads // 32) * self.groups * (BLOCK_BYTES // 4)
            self.scale_rows = self.warps_n // 2 + 1
            self.red_stride = self.cta_rows + 4
            self.buf_words = max(
                self.x_words + self.w_words,
                self.warps_k * self.x_rows * self.red_stride,
            )

        def smem_bytes(self) -> int:
            return (self.buf_words + self.scale_rows * self.cta_groups) * 4 + 64

        @cute.jit
        def __call__(
            self,
            weight: Int64,
            scales: Int64,
            x: Int64,
            y: Int64,
            partials: Int64,
            counters: Int64,
            rows: Int32,
            x_stride: Int32,
            y_stride: Int32,
            x_group_stride: Int32,
            y_group_stride: Int32,
            stream: cuda_drv.CUstream,
        ):
            @cute.struct
            class Storage:
                buf: cute.struct.Align[cute.struct.MemRange[Uint32, self.buf_words], 16]
                scale: cute.struct.Align[
                    cute.struct.MemRange[Uint32, self.scale_rows * self.cta_groups], 16
                ]
                last: cute.struct.MemRange[Int32, 1]

            self.kernel(
                weight,
                scales,
                x,
                y,
                partials,
                counters,
                rows,
                x_stride,
                y_stride,
                x_group_stride,
                y_group_stride,
                Storage,
            ).launch(
                grid=(self.row_blocks, self.splits, self.num_groups),
                block=[self.threads, 1, 1],
                smem=Storage.size_in_bytes(),  # type: ignore[attr-defined]
                stream=stream,
            )

        @cute.kernel
        def kernel(
            self,
            weight: Int64,
            scales: Int64,
            x: Int64,
            y: Int64,
            partials: Int64,
            counters: Int64,
            rows: Int32,
            x_stride: Int32,
            y_stride: Int32,
            x_group_stride: Int32,
            y_group_stride: Int32,
            Storage: cutlass.Constexpr,
        ):
            tid, _, _ = cute.arch.thread_idx()
            block, split, grp = cute.arch.block_idx()
            warp = tid // 32
            lane = tid % 32
            wn = warp % self.warps_n
            wk = warp // self.warps_n
            g = lane // 4
            q = lane % 4
            groups = self.groups
            k_groups = self.k // GROUP
            tile = block * self.warps_n + wn
            first = split * self.cta_groups + wk * groups

            if cutlass.const_expr(self.num_groups > 1):
                grp64 = Int64(grp)
                weight = weight + grp64 * Int64(self.group_weight_bytes)
                scales = scales + grp64 * Int64(self.group_scale_bytes)
                x = x + grp64 * Int64(x_group_stride) * 2
                y = y + grp64 * Int64(y_group_stride) * 2
                partials = partials + grp64 * Int64(self.group_partials_bytes)
                counters = counters + grp64 * Int64(self.row_blocks * 4)

            smem = SmemAllocator()
            storage = smem.allocate(Storage)
            x_base = Int32(storage.buf.data_ptr().toint())
            scale_base = Int32(storage.scale.data_ptr().toint())

            # ---- copy group 0: CTA's columns of x and scale factors ----
            vectors = self.cta_cols // 8
            total = self.x_rows * vectors
            for it in cutlass.range_constexpr((total + self.threads - 1) // self.threads):
                c = tid + it * self.threads
                if c < total:
                    r = c // vectors
                    v = c % vectors
                    source = x
                    size = Int32(0)
                    if r < rows:
                        source = (
                            x
                            + (Int64(r) * Int64(x_stride) + Int64(split * self.cta_cols + v * 8)) * 2
                        )
                        size = Int32(16)
                    copy_async(x_base + (r * self.row_words + v * 4) * 4, source, size)

            scale_row0 = block * self.warps_n // 2
            total = self.scale_rows * self.cta_groups
            for it in cutlass.range_constexpr((total + self.threads - 1) // self.threads):
                c = tid + it * self.threads
                if c < total:
                    r = cutlass.min(scale_row0 + c // self.cta_groups, self.n // GROUP - 1)
                    column = split * self.cta_groups + c % self.cta_groups
                    copy_async_word(
                        scale_base + c * 4,
                        scales + (Int64(r) * k_groups + Int64(column)) * 4,
                    )
            cute.arch.cp_async_commit_group()

            # ---- copy groups 1..groups: each lane's 16 bytes of each block ----
            w_lane = (
                x_base
                + (self.x_words + warp * groups * (BLOCK_BYTES // 4)) * 4
                + lane * LANE_BYTES
            )
            address = (
                weight
                + (Int64(tile) * k_groups + Int64(first)) * BLOCK_BYTES
                + Int64(lane * LANE_BYTES)
            )
            for i in cutlass.range_constexpr(groups):
                copy_async_weights(w_lane + i * BLOCK_BYTES, address + i * BLOCK_BYTES)
                cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(groups)
            cute.arch.barrier()

            # ---- decode E4M3 -> BF16 in registers and run mma.sync.m16n8k16 ----
            acc = cute.make_rmem_tensor(cute.make_layout((self.x_tiles, 4)), Float32)
            acc.fill(0.0)
            scale_row = (tile // 2 - scale_row0) * self.cta_groups + wk * groups
            for i in cutlass.range_constexpr(groups):
                cute.arch.cp_async_wait_group(groups - 1 - i)
                raw = load_shared(w_lane + i * BLOCK_BYTES)
                scale = load_shared_word(scale_base + (scale_row + i) * 4)
                a = []
                for j in cutlass.range_constexpr(4):
                    even, odd = decode_pairs(raw[j], scale)
                    a.append(even)
                    a.append(odd)
                column = (wk * groups + i) * 16 + q * 4
                for t in cutlass.range_constexpr(self.x_tiles):
                    b = load_shared(x_base + ((t * X_TILE + g) * self.row_words + column) * 4)
                    c = [acc[t, j] for j in range(4)]
                    c = mma_bf16(c, a[0:4], b[0:2])
                    c = mma_bf16(c, a[4:8], b[2:4])
                    for j in cutlass.range_constexpr(4):
                        acc[t, j] = c[j]
            cute.arch.barrier()

            # ---- reduce warps_k partial sums in warp order ----
            red = storage.buf.get_tensor(
                cute.make_layout(
                    (self.warps_k, self.x_rows, self.cta_rows),
                    stride=(self.x_rows * self.red_stride, self.red_stride, 1),
                ),
                dtype=Float32,
            )
            for t in cutlass.range_constexpr(self.x_tiles):
                for j in cutlass.range_constexpr(4):
                    x_row = t * X_TILE + 2 * q + j % 2
                    red[wk, x_row, wn * TILE_ROWS + g + 8 * (j // 2)] = acc[t, j]
            cute.arch.barrier()

            quads = self.cta_rows // 4
            total = self.x_rows * quads
            trips = (total + self.threads - 1) // self.threads
            n0 = block * self.cta_rows
            for it in cutlass.range_constexpr(trips):
                c = tid + it * self.threads
                r = c // quads
                v = (c % quads) * 4
                if c < total and r < rows:
                    sums = [red[0, r, v + e] for e in range(4)]
                    for w in cutlass.range_constexpr(1, self.warps_k):
                        for e in cutlass.range_constexpr(4):
                            sums[e] = sums[e] + red[w, r, v + e]
                    if cutlass.const_expr(self.splits == 1):
                        store_pair(
                            y + (Int64(r) * Int64(y_stride) + Int64(n0 + v)) * 2,
                            fp32x2_to_bf16x2(sums[0], sums[1]),
                            fp32x2_to_bf16x2(sums[2], sums[3]),
                        )
                    else:
                        store_partials(
                            partials + ((Int64(split) * self.x_rows + r) * self.n + Int64(n0 + v)) * 4,
                            sums,
                        )

            if cutlass.const_expr(self.splits > 1):
                last = storage.last.get_tensor(cute.make_layout(1))
                fence_gpu()
                cute.arch.barrier()
                counter = counters + Int64(block) * 4
                if tid == 0:
                    last[0] = Int32(0)
                    if ticket(counter) == Uint32(self.splits - 1):
                        last[0] = Int32(1)
                cute.arch.barrier()
                if last[0] == 1:
                    fence_gpu()
                    for it in cutlass.range_constexpr(trips):
                        c = tid + it * self.threads
                        r = c // quads
                        v = (c % quads) * 4
                        if c < total and r < rows:
                            base = partials + (Int64(r) * self.n + Int64(n0 + v)) * 4
                            loaded = [
                                load_partials(base + Int64(s * self.x_rows * self.n * 4))
                                for s in range(self.splits)
                            ]
                            sums = loaded[0]
                            for s in cutlass.range_constexpr(1, self.splits):
                                for e in cutlass.range_constexpr(4):
                                    sums[e] = sums[e] + loaded[s][e]
                            store_pair(
                                y + (Int64(r) * Int64(y_stride) + Int64(n0 + v)) * 2,
                                fp32x2_to_bf16x2(sums[0], sums[1]),
                                fp32x2_to_bf16x2(sums[2], sums[3]),
                            )
                    if tid == 0:
                        store_u32(counter, Uint32(0))

    _CUTE_RUNTIME = {
        'cuda_drv': cuda_drv,
        'cute': cute,
        'Int32': Int32,
        'Int64': Int64,
        'make_fake_stream': make_fake_stream,
        'Mxfp8Gemv': Mxfp8Gemv,
    }
    _CUTE_AVAILABLE = True
    return _CUTE_RUNTIME


def is_cute_mxfp8_gemv_available(device: torch.device | str | int | None = None) -> bool:
    """Return True if CUTLASS CuTe DSL is importable and target device is
    SM80+."""
    if not torch.cuda.is_available():
        return False
    if device is not None:
        dev = torch.device(device)
        if dev.type != 'cuda':
            return False
        cap = torch.cuda.get_device_capability(dev)
    else:
        cap = torch.cuda.get_device_capability()
    if cap < (8, 0):
        return False
    return _ensure_cute_runtime() is not None


def _extract_ue8m0_codes(scales: torch.Tensor, expected_rows: int, expected_cols: int) -> torch.Tensor | None:
    """Validate and extract uint8 UE8M0 scale codes ``<= MAX_SCALE_CODE``, or
    None.

    Accepts:
    - ``float8_e8m0fnu`` / ``uint8`` of shape ``[expected_rows, expected_cols]``
      (or row-expanded ``[expected_rows * 32, expected_cols]`` with identical rows per block).
    - ``float32`` of shape ``[expected_rows, expected_cols]`` where every entry is
      an exact UE8M0 power of two ``2^(c - 127)`` with ``0 <= c <= MAX_SCALE_CODE``.
    Returns ``None`` on any violation (never silently clamps or rounds).
    """
    e8m0_dtype = getattr(torch, 'float8_e8m0fnu', None)
    if scales.dtype == torch.uint8 or (e8m0_dtype is not None and scales.dtype == e8m0_dtype):
        raw = scales.contiguous().view(torch.uint8)
        if raw.shape == (expected_rows * GROUP, expected_cols):
            expanded = raw.view(expected_rows, GROUP, expected_cols)
            blocks = expanded[:, 0]
            valid = (expanded == blocks.unsqueeze(1)).all()
            if blocks.numel() > 0:
                valid = valid & (blocks.max() <= MAX_SCALE_CODE)
            if not bool(valid.item()):
                return None
            return blocks.contiguous()
        if raw.shape != (expected_rows, expected_cols):
            return None
        if raw.numel() > 0 and int(raw.max().item()) > MAX_SCALE_CODE:
            return None
        return raw.contiguous()

    if scales.dtype == torch.float32:
        if scales.shape != (expected_rows, expected_cols):
            return None
        if scales.numel() == 0:
            return torch.empty((expected_rows, expected_cols), dtype=torch.uint8, device=scales.device)
        bits = scales.contiguous().view(torch.int32)
        # Positive normal power-of-two: sign=0, mantissa=0, 1 <= exp <= MAX_SCALE_CODE.
        # Exact UE8M0 code 0 (2^-127): FP32 subnormal bits == 0x00400000.
        is_code0 = bits == 0x00400000
        exp = (bits >> 23) & 0xFF
        is_pow2_normal = ((bits & 0x807FFFFF) == 0) & (exp >= 1) & (exp <= MAX_SCALE_CODE)
        if not bool((is_pow2_normal | is_code0).all().item()):
            return None
        codes = torch.where(is_code0, torch.zeros_like(exp), exp).to(torch.uint8)
        return codes.contiguous()

    return None


def pack_mxfp8_weight(
    weight: torch.Tensor,
    scales: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Pack a 2D block-32 FP8 weight ``[N, K]`` + scale into CuTe GEMV layout.

    Returns ``(packed_w [N//16, K//32, 512] uint8, factors [N//32, K//32] int32)``
    or ``None`` if the shape, dtype, scale exactness, or ``MAX_SCALE_CODE = 134``
    guard is not satisfied.
    """
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f'pack_mxfp8_weight requires weight.dtype == torch.float8_e4m3fn '
            f'(CuTe decode_pairs() is E4M3FN-specific), got {weight.dtype}.'
        )
    if weight.ndim != 2:
        return None
    n, k = weight.shape
    if n == 0 or k == 0 or (n % GROUP) != 0 or (k % GROUP) != 0:
        return None

    blocks = _extract_ue8m0_codes(scales, n // GROUP, k // GROUP)
    if blocks is None:
        return None

    codes = weight.contiguous().view(torch.uint8)
    packed = (
        codes.view(n // TILE_ROWS, 2, 8, k // GROUP, 4, 4, 2)
        .permute(0, 3, 2, 4, 5, 6, 1)
        .contiguous()
        .view(n // TILE_ROWS, k // GROUP, BLOCK_BYTES)
    )
    factors = ((blocks.to(torch.int32) + 120) * 0x00800080).contiguous()
    return packed, factors


def pack_wo_a_mxfp8(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    n_groups: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Pack grouped ``wo_a`` block-32 FP8 weights for :func:`v41_wo_a_fp8_bmm`.

    Accepts either:
    - 3D ``weight [G, R, K]`` with 3D ``scale [G, R//32, K//32]`` (or ``[G, R, K//32]``), OR
    - 2D ``weight [G * R, K]`` with 2D ``scale [G * R // 32, K // 32]`` and ``n_groups=G``
      (defaults to ``1`` if ``n_groups is None``).

    Returns ``(packed_w [G, R//16, K//32, 512] uint8, packed_s [G, R//32, K//32] int32)``
    or ``None`` when unsupported (e.g. scale code > 134 or unaligned ``R``/``K``).
    """
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f'pack_wo_a_mxfp8 requires weight.dtype == torch.float8_e4m3fn '
            f'(CuTe decode_pairs() is E4M3FN-specific), got {weight.dtype}.'
        )
    if weight.ndim == 3:
        g, r, k = weight.shape
        if n_groups is not None and g != n_groups:
            return None
        if g <= 0 or r == 0 or k == 0 or (r % GROUP) != 0 or (k % GROUP) != 0:
            return None
        if scale.ndim != 3 or scale.shape[0] != g:
            return None
        w_3d = weight
        s_3d = scale
    elif weight.ndim == 2:
        g = 1 if n_groups is None else int(n_groups)
        if g <= 0 or weight.shape[0] % g != 0:
            return None
        r = weight.shape[0] // g
        k = weight.shape[1]
        if r == 0 or k == 0 or (r % GROUP) != 0 or (k % GROUP) != 0:
            return None
        if scale.ndim != 2 or scale.shape[0] % g != 0:
            return None
        w_3d = weight.contiguous().view(g, r, k)
        s_3d = scale.contiguous().view(g, scale.shape[0] // g, scale.shape[1])
    else:
        return None

    if weight.is_cuda and (
        not is_cute_mxfp8_gemv_enabled() or not is_cute_mxfp8_gemv_available(weight.device)
    ):
        return None

    # Validate and pack all groups in one batched call to avoid per-group host syncs.
    w_2d = w_3d.contiguous().view(g * r, k)
    s_2d = s_3d.contiguous().view(g * s_3d.shape[1], s_3d.shape[2])
    res = pack_mxfp8_weight(w_2d, s_2d)
    if res is None:
        return None
    pw = res[0].view(g, r // TILE_ROWS, k // GROUP, BLOCK_BYTES).contiguous()
    ps = res[1].view(g, r // GROUP, k // GROUP).contiguous()
    if pw.is_cuda and not torch.cuda.is_current_stream_capturing():
        warmup_wo_a_fp8_bmm(pw)
    return pw, ps


def alloc_gemv_counters(packed_w: torch.Tensor) -> torch.Tensor:
    """Allocate zeroed per-layer split-K ticket counters for packed dense or
    grouped weights."""
    if packed_w.ndim == 3:
        num = packed_w.shape[0]
    elif packed_w.ndim == 4:
        num = packed_w.shape[0] * packed_w.shape[1]
    else:
        raise ValueError(f'Unexpected packed_w shape {tuple(packed_w.shape)}')
    return torch.zeros(num, dtype=torch.int32, device=packed_w.device)


def alloc_wo_a_counters(packed_w: torch.Tensor) -> torch.Tensor:
    """Alias of :func:`alloc_gemv_counters` for grouped ``wo_a`` weights."""
    return alloc_gemv_counters(packed_w)


@functools.cache
def _device_limits(device_index: int) -> tuple[int, int]:
    """Query shared-memory and SM limits for a CUDA device."""
    props = torch.cuda.get_device_properties(device_index)
    smem = getattr(props, 'shared_memory_per_block_optin', props.shared_memory_per_block)
    return int(props.multi_processor_count), int(smem)


@functools.cache
def default_config(n: int, k: int, rows: int, device_index: int, num_groups: int = 1) -> GemvConfig:
    """Select the CTA work split minimizing modeled busiest-SM cost."""
    rt = _ensure_cute_runtime()
    assert rt is not None, 'CuTe DSL runtime unavailable'
    Mxfp8Gemv = rt['Mxfp8Gemv']
    sms, smem_limit = _device_limits(device_index)
    x_tiles = (rows + X_TILE - 1) // X_TILE
    tiles = n // TILE_ROWS
    k_groups = k // GROUP
    candidates: list[tuple[bool, float, GemvConfig]] = []
    for warps_n in (1, 2, 4, 8, 16):
        for warps_k in (1, 2, 4, 8, 16):
            if tiles % warps_n or warps_n * warps_k > 16:
                continue
            for groups in range(1, 17):
                if k_groups % (warps_k * groups):
                    continue
                cfg = GemvConfig(warps_n, warps_k, groups)
                kernel = Mxfp8Gemv(n, k, x_tiles, cfg, num_groups=num_groups)
                split_read = kernel.splits * kernel.cta_rows * kernel.x_rows * 4
                if kernel.smem_bytes() > smem_limit or (kernel.splits > 1 and split_read > _MAX_SPLIT_READ):
                    continue
                ctas = kernel.row_blocks * kernel.splits * num_groups
                busiest = -(-ctas // sms)
                cost = busiest * (
                    kernel.cta_rows * kernel.cta_cols
                    + _X_COST * 2 * rows * kernel.cta_cols
                    + _BLOCK_COST * groups
                )
                if kernel.splits > 1:
                    cost += _SPLIT_COST + kernel.splits * kernel.cta_rows * rows * 4
                fills = (sms // 2) <= ctas <= (4 * sms)
                candidates.append((not fills, cost, cfg))
    assert candidates, f'No CuTe MXFP8 GEMV split fits shape n={n}, k={k}, groups={num_groups}'
    return min(candidates, key=lambda c: (c[0], c[1]))[2]


@functools.cache
def _compiled_kernel(device_index: int, n: int, k: int, x_tiles: int, config: GemvConfig, num_groups: int = 1):
    """Compile or fetch a cached CuTe DSL MXFP8 GEMV kernel specialization."""
    rt = _ensure_cute_runtime()
    assert rt is not None, 'CuTe DSL runtime unavailable'
    cute = rt['cute']
    Int32 = rt['Int32']
    Int64 = rt['Int64']
    make_fake_stream = rt['make_fake_stream']
    Mxfp8Gemv = rt['Mxfp8Gemv']
    with torch.cuda.device(device_index):
        return cute.compile(
            Mxfp8Gemv(n, k, x_tiles, config, num_groups=num_groups),
            *(Int64(0),) * 6,
            *(Int32(1),) * 5,
            make_fake_stream(),
        )


_SHARED_COUNTERS_CACHE: dict[tuple[int, int], torch.Tensor] = {}


def _shared_counters(
    device_index: int,
    min_count: int = COUNTERS,
    *,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return per-stream atomic split-K reduction counters on the target
    device."""
    target_size = max(COUNTERS, int(min_count))
    stream_id = int(torch.cuda.current_stream(device_index).cuda_stream) if torch.cuda.is_available() else 0
    key = (device_index, stream_id)
    cached = _SHARED_COUNTERS_CACHE.get(key)
    if cached is not None and cached.numel() >= target_size:
        return cached
    target_dev = device if device is not None else f'cuda:{device_index}'
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return torch.zeros(target_size, dtype=torch.int32, device=target_dev)
    with torch.inference_mode(False), torch.no_grad():
        buf = torch.zeros(target_size, dtype=torch.int32, device=target_dev)
    _SHARED_COUNTERS_CACHE[key] = buf
    return buf


def _current_cu_stream(device_index: int):
    """Wrap the current PyTorch CUDA stream as a CuTe driver CUstream."""
    rt = _ensure_cute_runtime()
    assert rt is not None
    return rt['cuda_drv'].CUstream(torch.cuda.current_stream(device_index).cuda_stream)


def warmup_cute_mxfp8_gemv(
    n: int,
    k: int,
    device: torch.device | str | int | None = None,
    *,
    num_groups: int = 1,
    rows_buckets: tuple[int, ...] | None = None,
    default_max_m: int = DEFAULT_MAX_M,
) -> bool:
    """Pre-compile CuTe MXFP8 GEMV kernels before CUDA graph capture."""
    if not is_cute_mxfp8_gemv_enabled() or not is_cute_mxfp8_gemv_available(device):
        return False
    if n <= 0 or k <= 0 or (n % GROUP) != 0 or (k % GROUP) != 0 or num_groups <= 0:
        return False
    max_m = get_cute_mxfp8_gemv_max_m(default_max_m)
    if max_m <= 0:
        return False
    dev = torch.device(device) if device is not None else torch.device('cuda', torch.cuda.current_device())
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    # Split-K tuning depends on the exact row count as well as x_tiles.
    # Warm each distinct configuration reachable inside the default buckets.
    if rows_buckets is None:
        rows_buckets = tuple(range(1, max_m + 1, X_TILE))
        rows_to_warm = (r for start in rows_buckets for r in range(start, min(start + X_TILE, max_m + 1)))
    else:
        rows_to_warm = (min(max(1, r), max_m) for r in rows_buckets)
    seen: set[tuple[int, GemvConfig]] = set()
    try:
        for rows in rows_to_warm:
            xt = (rows + X_TILE - 1) // X_TILE
            cfg = default_config(n, k, rows, dev_idx, num_groups=num_groups)
            key = (xt, cfg)
            if key not in seen:
                _compiled_kernel(dev_idx, n, k, xt, cfg, num_groups=num_groups)
                seen.add(key)
        _shared_counters(dev_idx, max(COUNTERS, (n // TILE_ROWS) * num_groups))
        return True
    except Exception as exc:
        logger.warning('Failed to warm up CuTe MXFP8 GEMV (N=%d, K=%d, G=%d): %s', n, k, num_groups, exc)
        return False


def warmup_wo_a_fp8_bmm(
    packed_w: torch.Tensor,
    rows_buckets: tuple[int, ...] | None = None,
) -> bool:
    """Pre-compile grouped ``wo_a`` CuTe GEMV kernels before CUDA graph
    capture."""
    if packed_w.ndim != 4 or not packed_w.is_cuda:
        return False
    g, r_tiles, k_groups, _ = packed_w.shape
    return warmup_cute_mxfp8_gemv(
        r_tiles * TILE_ROWS,
        k_groups * GROUP,
        packed_w.device,
        num_groups=g,
        rows_buckets=rows_buckets,
        default_max_m=get_wo_a_fp8_max_tokens(g),
    )


def _tensors_overlap_2d(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Return True if two non-empty 2D tensors on the same device alias or
    overlap in memory."""
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_start = a.data_ptr()
    b_start = b.data_ptr()
    if a_start == b_start:
        return True
    a_span = ((a.shape[0] - 1) * a.stride(0) + (a.shape[1] - 1) * a.stride(1) + 1) * a.element_size()
    b_span = ((b.shape[0] - 1) * b.stride(0) + (b.shape[1] - 1) * b.stride(1) + 1) * b.element_size()
    return a_start < (b_start + b_span) and b_start < (a_start + a_span)


def mxfp8_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    out: torch.Tensor | None = None,
    config: GemvConfig | None = None,
    counters: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``x [M, K] @ dequant(W)^T -> [M, N]`` BF16 via CuTe DSL MMA for
    ``1 <= M <= 48``."""
    if x.ndim != 2:
        raise ValueError(f'mxfp8_gemv expects 2D x, got shape {tuple(x.shape)}.')
    rows, k = x.shape
    if not (1 <= rows <= MAX_ROWS):
        raise ValueError(f'mxfp8_gemv requires 1 <= M <= {MAX_ROWS}, got M={rows}.')
    if x.dtype != torch.bfloat16:
        raise ValueError(f'mxfp8_gemv requires x.dtype == torch.bfloat16, got {x.dtype}.')
    if k <= 0 or (k % GROUP) != 0:
        raise ValueError(f'mxfp8_gemv requires K > 0 divisible by {GROUP}, got K={k}.')
    if x.stride(1) != 1 or (x.stride(0) % 8) != 0 or (x.data_ptr() % 16) != 0:
        raise ValueError(
            f'mxfp8_gemv requires row-major 16B-aligned x (stride(1)==1, stride(0)%8==0), '
            f'got stride={x.stride()}, ptr%16={x.data_ptr() % 16}.'
        )
    if weight.ndim != 3:
        raise ValueError(f'mxfp8_gemv expects 3D packed weight, got shape {tuple(weight.shape)}.')
    n = weight.shape[0] * TILE_ROWS
    if n <= 0 or (n % GROUP) != 0 or weight.shape != (n // TILE_ROWS, k // GROUP, BLOCK_BYTES):
        raise ValueError(
            f'mxfp8_gemv packed weight shape mismatch: got {tuple(weight.shape)} for K={k}.'
        )
    if weight.dtype != torch.uint8 or not weight.is_contiguous():
        raise ValueError(
            f'mxfp8_gemv requires contiguous uint8 packed weight, got {weight.dtype}/contig={weight.is_contiguous()}.'
        )
    if (
        scales.ndim != 2
        or scales.shape != (n // GROUP, k // GROUP)
        or scales.dtype != torch.int32
        or not scales.is_contiguous()
    ):
        raise ValueError(
            f'mxfp8_gemv requires contiguous int32 scales {(n // GROUP, k // GROUP)}, '
            f'got {tuple(scales.shape)}/{scales.dtype}/contig={scales.is_contiguous()}.'
        )
    if out is not None:
        if out.ndim != 2 or out.shape != (rows, n):
            raise ValueError(f'mxfp8_gemv requires out shape {(rows, n)}, got {tuple(out.shape)}.')
        if out.dtype != torch.bfloat16:
            raise ValueError(f'mxfp8_gemv requires out.dtype == torch.bfloat16, got {out.dtype}.')
        if out.stride(-1) != 1 or out.stride(0) < n or (out.stride(0) % 4) != 0 or (out.data_ptr() % 8) != 0:
            raise ValueError(
                f'mxfp8_gemv requires out.stride(-1)==1, out.stride(0)>={n} (%4==0), 8B-aligned; '
                f'got stride={out.stride()}, ptr%8={out.data_ptr() % 8}.'
            )
        if _tensors_overlap_2d(out, x):
            raise ValueError('mxfp8_gemv does not allow out to alias or overlap x.')
    if counters is not None and (counters.dtype != torch.int32 or not counters.is_contiguous()):
        raise ValueError(
            f'mxfp8_gemv requires contiguous int32 counters, got {counters.dtype}/contig={counters.is_contiguous()}.'
        )
    if (
        weight.device != x.device
        or scales.device != x.device
        or (out is not None and out.device != x.device)
        or (counters is not None and counters.device != x.device)
    ):
        raise ValueError(
            f'mxfp8_gemv requires all tensors on the same device: x={x.device}, weight={weight.device}, '
            f'scales={scales.device}, out={out.device if out is not None else None}, '
            f'counters={counters.device if counters is not None else None}.'
        )
    if not x.is_cuda or (out is not None and not out.is_cuda) or (counters is not None and not counters.is_cuda):
        raise ValueError(f'mxfp8_gemv requires CUDA tensors, got device {x.device}.')

    rt = _ensure_cute_runtime()
    if rt is None:
        raise RuntimeError('CuTe DSL MXFP8 GEMV runtime is unavailable.')
    if out is None:
        out = torch.empty((rows, n), dtype=torch.bfloat16, device=x.device)

    dev_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    if config is None:
        config = default_config(n, k, rows, dev_idx, num_groups=1)
    x_tiles = (rows + X_TILE - 1) // X_TILE
    splits = config.splits(k)
    row_blocks = n // TILE_ROWS // config.warps_n
    if counters is None:
        counters = _shared_counters(dev_idx, row_blocks)
    if row_blocks > counters.numel():
        raise ValueError(f'mxfp8_gemv requires counters.numel() >= {row_blocks}, got {counters.numel()}.')
    work = splits * X_TILE * x_tiles * n if splits > 1 else 0
    partials = torch.empty(work, dtype=torch.float32, device=x.device)
    Int32, Int64 = rt['Int32'], rt['Int64']
    _compiled_kernel(dev_idx, n, k, x_tiles, config, num_groups=1)(
        Int64(weight.data_ptr()),
        Int64(scales.data_ptr()),
        Int64(x.data_ptr()),
        Int64(out.data_ptr()),
        Int64(partials.data_ptr() if work > 0 else 0),
        Int64(counters.data_ptr()),
        Int32(rows),
        Int32(x.stride(0)),
        Int32(out.stride(0)),
        Int32(0),
        Int32(0),
        _current_cu_stream(dev_idx),
    )
    return out


def try_cute_mxfp8_gemv(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    packed_s: torch.Tensor,
    *,
    counters: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    max_m: int | None = None,
) -> torch.Tensor | None:
    """Run CuTe MXFP8 GEMV if enabled and inputs satisfy alignment/M
    constraints, else None."""
    if not is_cute_mxfp8_gemv_enabled():
        return None
    if x.ndim != 2 or not x.is_cuda or x.dtype != torch.bfloat16:
        return None
    rows, k = x.shape
    limit = get_cute_mxfp8_gemv_max_m() if max_m is None else min(MAX_ROWS, int(max_m))
    if rows <= 0 or rows > limit:
        return None
    if k <= 0 or (k % GROUP) != 0:
        return None
    if x.stride(1) != 1 or (x.stride(0) % 8) != 0 or (x.data_ptr() % 16) != 0:
        return None
    if (
        packed_w.ndim != 3
        or packed_w.dtype != torch.uint8
        or not packed_w.is_cuda
        or packed_w.device != x.device
        or not packed_w.is_contiguous()
    ):
        return None
    n = packed_w.shape[0] * TILE_ROWS
    if n <= 0 or (n % GROUP) != 0 or packed_w.shape != (n // TILE_ROWS, k // GROUP, BLOCK_BYTES):
        return None
    if (
        packed_s.ndim != 2
        or packed_s.dtype != torch.int32
        or not packed_s.is_cuda
        or packed_s.device != x.device
        or not packed_s.is_contiguous()
        or packed_s.shape != (n // GROUP, k // GROUP)
    ):
        return None
    if out is not None and (
        out.ndim != 2
        or out.shape != (rows, n)
        or out.dtype != torch.bfloat16
        or not out.is_cuda
        or out.device != x.device
        or out.stride(-1) != 1
        or out.stride(0) < n
        or (out.stride(0) % 4) != 0
        or (out.data_ptr() % 8) != 0
        or _tensors_overlap_2d(out, x)
    ):
        return None
    if counters is not None and (
        not counters.is_cuda
        or counters.device != x.device
        or counters.dtype != torch.int32
        or not counters.is_contiguous()
        or counters.numel() <= 0
    ):
        return None
    if not is_cute_mxfp8_gemv_available(x.device):
        return None
    return mxfp8_gemv(x, packed_w, packed_s, out=out, counters=counters)


def v41_wo_a_fp8_bmm(
    x: torch.Tensor,
    packed_w: torch.Tensor,
    packed_s: torch.Tensor,
    out_or_counters: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
    counters: torch.Tensor | None = None,
    max_rows: int | None = None,
) -> torch.Tensor | None:
    """Small-M grouped ``wo_a`` FP8 BMM via single-launch CuTe DSL BF16-MMA.

    Supports both the ``V41GroupedWoA.forward`` 4-positional-arg contract
    ``v41_wo_a_fp8_bmm(x, packed_w, packed_s, output)`` (BF16 ``output``) and
    explicit ``counters`` (int32) passed positionally or by keyword.

    Args:
        x: ``[T, G, K]`` BF16 input (or ``[T, K]`` when ``G == 1``).
        packed_w: ``[G, R//16, K//32, 512]`` uint8 from :func:`pack_wo_a_mxfp8`.
        packed_s: ``[G, R//32, K//32]`` int32 from :func:`pack_wo_a_mxfp8`.
        out_or_counters: Optional preallocated BF16 ``output`` tensor (matching
            ``V41GroupedWoA.forward``) or int32 split-K ``counters`` buffer.
        out: Optional preallocated ``[T, G, R]`` (or ``[T, R]``) BF16 output.
        counters: Optional ``[G * (R//16)]`` (or ``[G, R//16]``) zeroed int32
            per-layer ticket counters (recommended for multi-stream/graph safety).
        max_rows: Optional override for max ``T`` (default :func:`get_wo_a_fp8_max_tokens`).

    Returns:
        Output tensor of shape ``[T, G, R]`` (matching ``x`` rank), or ``None``
        when ``T > max_rows`` or preconditions fail (caller falls back to BF16 BMM).
    """
    if out_or_counters is not None:
        if out_or_counters.dtype == torch.int32 and counters is None:
            counters = out_or_counters
        elif out is None:
            out = out_or_counters
    if not is_cute_mxfp8_gemv_enabled():
        return None
    if packed_w.ndim != 4 or packed_s.ndim != 3:
        return None
    g, r_tiles, k_groups, blk_bytes = packed_w.shape
    r = r_tiles * TILE_ROWS
    k = k_groups * GROUP
    if blk_bytes != BLOCK_BYTES or packed_s.shape != (g, r // GROUP, k_groups):
        return None

    squeeze_2d = x.ndim == 2
    if squeeze_2d:
        if g != 1:
            return None
        x_3d = x.unsqueeze(1)
    elif x.ndim == 3:
        x_3d = x
    else:
        return None

    rows = x_3d.shape[0]
    if x_3d.shape[1] != g or x_3d.shape[2] != k:
        return None
    if rows == 0:
        if out is not None:
            return out
        shape = (0, r) if squeeze_2d else (0, g, r)
        return x.new_empty(shape, dtype=torch.bfloat16)

    limit = get_wo_a_fp8_max_tokens(g) if max_rows is None else min(MAX_ROWS, int(max_rows))
    if rows > limit:
        return None
    if not x_3d.is_cuda or x_3d.dtype != torch.bfloat16:
        return None
    if packed_w.device != x_3d.device or packed_s.device != x_3d.device:
        return None
    if not packed_w.is_contiguous() or not packed_s.is_contiguous():
        return None
    if not is_cute_mxfp8_gemv_available(x_3d.device):
        return None

    # Ensure x satisfies 16B alignment (contiguous [T, G, K] always has stride % 8 == 0 since K % 32 == 0).
    if (
        x_3d.stride(2) != 1
        or (x_3d.stride(0) % 8) != 0
        or (x_3d.data_ptr() % 16) != 0
        or (g > 1 and (x_3d.stride(1) % 8) != 0)
    ):
        x_3d = x_3d.contiguous()

    if out is None:
        out_3d = torch.empty((rows, g, r), dtype=torch.bfloat16, device=x_3d.device)
        out_ret = out_3d.squeeze(1) if squeeze_2d else out_3d
    else:
        out_ret = out
        out_3d = out.unsqueeze(1) if (squeeze_2d and out.ndim == 2) else out
        if (
            out_3d.shape != (rows, g, r)
            or out_3d.dtype != torch.bfloat16
            or not out_3d.is_cuda
            or out_3d.device != x_3d.device
            or out_3d.data_ptr() == x_3d.data_ptr()
        ):
            return None
        if (
            out_3d.stride(2) != 1
            or (out_3d.stride(0) % 4) != 0
            or (out_3d.data_ptr() % 8) != 0
            or (g > 1 and (out_3d.stride(1) % 4) != 0)
        ):
            out_3d = torch.empty((rows, g, r), dtype=torch.bfloat16, device=x_3d.device)
            out_ret = out_3d.squeeze(1) if squeeze_2d else out_3d

    rt = _ensure_cute_runtime()
    if rt is None:
        return None
    dev_idx = x_3d.device.index if x_3d.device.index is not None else torch.cuda.current_device()
    cfg = default_config(r, k, rows, dev_idx, num_groups=g)
    x_tiles = (rows + X_TILE - 1) // X_TILE
    splits = cfg.splits(k)
    row_blocks = r // TILE_ROWS // cfg.warps_n
    needed_counters = g * row_blocks

    if counters is None:
        counters_buf = _shared_counters(dev_idx, needed_counters)
    else:
        counters_buf = counters.reshape(-1)
        if (
            not counters_buf.is_cuda
            or counters_buf.device != x_3d.device
            or counters_buf.dtype != torch.int32
            or not counters_buf.is_contiguous()
            or counters_buf.numel() < needed_counters
        ):
            return None

    work = g * splits * X_TILE * x_tiles * r if splits > 1 else 0
    partials = torch.empty(work, dtype=torch.float32, device=x_3d.device)
    Int32, Int64 = rt['Int32'], rt['Int64']
    _compiled_kernel(dev_idx, r, k, x_tiles, cfg, num_groups=g)(
        Int64(packed_w.data_ptr()),
        Int64(packed_s.data_ptr()),
        Int64(x_3d.data_ptr()),
        Int64(out_3d.data_ptr()),
        Int64(partials.data_ptr() if work > 0 else 0),
        Int64(counters_buf.data_ptr()),
        Int32(rows),
        Int32(x_3d.stride(0)),
        Int32(out_3d.stride(0)),
        Int32(x_3d.stride(1) if g > 1 else 0),
        Int32(out_3d.stride(1) if g > 1 else 0),
        _current_cu_stream(dev_idx),
    )
    return out_ret


v41_wo_a_fp8_bmm._supports_counters_kwarg = True
