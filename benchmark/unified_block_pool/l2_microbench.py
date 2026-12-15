#!/usr/bin/env python3
"""L2 kernel micro-benchmark: page-major vs layer-major KV views (DESIGN.md v8 §5 L2).

Gate: every listed kernel on page-major unified-pool views (per-layer as_strided,
page stride > page payload) must reach >= 97% of its layer-major
(PackedBlockCacheLayout) throughput; median of 5 timed CUDA-event runs after
warm-up, L2 flushed between runs.

Run from the repo root, e.g.:
  CUDA_VISIBLE_DEVICES=1 .venv/bin/python benchmark/unified_block_pool/l2_microbench.py \
      --gpu-shapes all --pages 512 --repeat 5 --warmup 3 --json .scratch/unified_block_pool/l2_microbench.json
"""
import argparse
import json
import math
import os
import statistics
import sys

import torch
import triton
import tilelang
from tilelang import language as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from lmdeploy.pytorch.engine.cache_engine.layout import (  # noqa: E402
    CacheTensorSpec,
    PageMajorBlockCacheLayout,
    PackedBlockCacheLayout,
    build_unified_state_view,
)
from lmdeploy.pytorch.engine.cache_engine.schema import CacheDesc  # noqa: E402
from lmdeploy.pytorch.kernels.cuda.fill_kv_cache import fill_kv_cache  # noqa: E402
from lmdeploy.pytorch.kernels.cuda.flatten_kv_cache import flatten_kv_cache  # noqa: E402
from lmdeploy.pytorch.kernels.cuda.kpool import read_raw_tail, write_raw_ring  # noqa: E402
from lmdeploy.pytorch.kernels.cuda.pagedattention import flash_attn_with_kvcache  # noqa: E402


@tilelang.jit(
    out_idx=[-2, -1],
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    },
)
def sparse_mla_fwd_nope(heads, dim, topk, kv_group=1, sm_scale=None, block_I=64, num_stages=1,
                        threads=256):
    """GLM-5.3 NoPE-512 SparseMLA (tail_dim=0) SM80 variant; .scratch tilelang_sm80_spike."""
    sm_scale = (sm_scale or (1.0 / dim) ** 0.5) * 1.44269504
    batch = T.dynamic('batch')
    seq_len = T.dynamic('seq_len')
    seq_len_kv = T.dynamic('seq_len_kv')
    head_kv = heads // kv_group
    padded_H = max(tilelang.math.next_power_of_2(head_kv), 16)
    BI, NI, D = block_I, tilelang.cdiv(topk, block_I), dim
    REPLICATE_H = head_kv // 64 if head_kv > 64 else 1
    H_per_block = padded_H if REPLICATE_H == 1 else 64
    dtype, accum_dtype = T.bfloat16, T.float32

    @T.prim_func
    def main(
        Q: T.Tensor([batch, seq_len, heads, D], dtype),
        KV: T.Tensor([batch, seq_len_kv, kv_group, D], dtype),
        Indices: T.Tensor([batch, seq_len, kv_group, topk], T.int32),
        Output: T.Tensor([batch, seq_len, heads, D], dtype),
        Lse: T.Tensor([batch, seq_len, heads], accum_dtype),
    ):
        with T.Kernel(seq_len * REPLICATE_H, batch, kv_group, threads=threads) as (bx, by, bz):
            Q_shared = T.alloc_shared([H_per_block, D], dtype)
            KV_shared = T.alloc_shared([BI, D], dtype)
            mask = T.alloc_fragment([BI], 'bool')
            acc_o = T.alloc_fragment([H_per_block, D], accum_dtype)
            acc_s = T.alloc_fragment([H_per_block, BI], accum_dtype)
            S_shared = T.alloc_shared([H_per_block, BI], dtype)
            sumexp = T.alloc_fragment([H_per_block], accum_dtype)
            sumexp_i = T.alloc_fragment([H_per_block], accum_dtype)
            alpha = T.alloc_fragment([H_per_block], accum_dtype)
            m_i = T.alloc_fragment([H_per_block], accum_dtype)
            m_i_prev = T.alloc_fragment([H_per_block], accum_dtype)
            T.fill(acc_o, 0)
            T.fill(sumexp, 0)
            T.fill(m_i, -(2**30))
            b_i, g_i = by, bz
            s_i = bx if REPLICATE_H == 1 else (bx // REPLICATE_H)
            H0 = g_i * padded_H + (0 if REPLICATE_H == 1 else (bx % REPLICATE_H) * 64)
            H1 = H0 + H_per_block
            T.copy(Q[b_i, s_i, H0:H1, :D], Q_shared)
            for i_i in T.Pipelined(NI, num_stages=num_stages):
                for bi_i in T.Parallel(BI):
                    mask[bi_i] = Indices[b_i, s_i, g_i, i_i * BI + bi_i] != -1
                for bi_i, d_i in T.Parallel(BI, D):
                    KV_shared[bi_i, d_i] = KV[b_i, Indices[b_i, s_i, g_i, i_i * BI + bi_i], g_i, d_i]
                for h_i, bi_i in T.Parallel(H_per_block, BI):
                    acc_s[h_i, bi_i] = T.if_then_else(mask[bi_i], 0, -T.infinity(acc_s.dtype))
                T.gemm(Q_shared, KV_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                T.copy(m_i, m_i_prev)
                T.reduce_max(acc_s, m_i, dim=1, clear=False)
                for h_i in T.Parallel(H_per_block):
                    m_i[h_i] = T.max(m_i[h_i], m_i_prev[h_i])
                for h_i in T.Parallel(H_per_block):
                    alpha[h_i] = T.exp2((m_i_prev[h_i] - m_i[h_i]) * sm_scale)
                for h_i, bi_i in T.Parallel(H_per_block, BI):
                    acc_s[h_i, bi_i] = T.exp2(acc_s[h_i, bi_i] * sm_scale - m_i[h_i] * sm_scale)
                T.reduce_sum(acc_s, sumexp_i, dim=1)
                for h_i in T.Parallel(H_per_block):
                    sumexp[h_i] = sumexp[h_i] * alpha[h_i] + sumexp_i[h_i]
                for h_i, d_i in T.Parallel(H_per_block, D):
                    acc_o[h_i, d_i] = acc_o[h_i, d_i] * alpha[h_i]
                T.copy(acc_s, S_shared)
                T.gemm(S_shared, KV_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)
            for h_i, d_i in T.Parallel(H_per_block, D):
                acc_o[h_i, d_i] /= sumexp[h_i]
            for h_i in T.Parallel(H_per_block):
                sumexp[h_i] = T.log2(sumexp[h_i]) + m_i[h_i] * sm_scale
            T.copy(acc_o, Output[b_i, s_i, H0:H1, :])
            T.copy(sumexp, Lse[b_i, s_i, H0:H1])

    return main

BLOCK_SIZE = 64  # tokens per kernel page (all three shapes)
PASS_RATIO = 0.97


def _spec(name, shape, dtype=torch.bfloat16):
    return CacheTensorSpec(name, CacheDesc(shape=list(shape), dtype=dtype, alignment=16))


# DESIGN.md v8 §2.3 anchored shapes (PR-A single anchor source; repo formulas).
SHAPES = {
    'qwen3_5_tp1': dict(
        specs=(_spec('k_cache', (BLOCK_SIZE, 4, 256)), _spec('v_cache', (BLOCK_SIZE, 4, 256))),
        num_layers=8,
        kv_heads=4,
        q_heads=32,
        head_dim=256,
        block_bytes=24 << 20,  # 12 pages of 2 MiB
    ),
    'qwen3_next_tp1': dict(
        specs=(_spec('k_cache', (BLOCK_SIZE, 2, 256)), _spec('v_cache', (BLOCK_SIZE, 2, 256))),
        num_layers=12,
        kv_heads=2,
        q_heads=16,
        head_dim=256,
        block_bytes=36 << 20,  # 24 pages of 1.5 MiB
    ),
    'glm5_tp1': dict(
        # MLA: one 512-dim shared KV per token (rope absorbed); v spec empty.
        specs=(_spec('k_cache', (BLOCK_SIZE, 1, 512)), _spec('v_cache', (BLOCK_SIZE, 1, 0))),
        num_layers=11,
        kv_heads=1,
        q_heads=64,
        head_dim=512,
        block_bytes=142737408,  # 198 pages of 704 KiB
    ),
}


def build_allocations(shape_name, num_pages, device):
    """Build layer-major and page-major allocations holding identical bytes."""
    cfg = SHAPES[shape_name]
    specs, num_layers = cfg['specs'], cfg['num_layers']
    packed = PackedBlockCacheLayout(specs, num_layers).allocate(num_pages, device)
    page_layout = PageMajorBlockCacheLayout(specs,
                                            num_layers,
                                            kv_base_offset_bytes=cfg['block_bytes'],
                                            block_bytes=cfg['block_bytes'])
    raw_pool, page_major = page_layout.allocate_with_backing(num_pages, device)

    # Mirror identical bytes: per layer, typed-view copy packed -> page-major.
    for layer in range(num_layers):
        for view_p, view_l in zip(page_major.tensor_views, packed.tensor_views):
            view_p[layer].copy_(view_l[layer])

    for vp, vl in zip(page_major.tensor_views, packed.tensor_views):
        assert torch.equal(vp, vl), f'{shape_name}: mirrored bytes differ'
    return cfg, packed, page_major, raw_pool


class L2Flusher:
    """Large dummy write invalidating L2 between timed runs (linear_attn precedent)."""

    def __init__(self, device):
        props = torch.cuda.get_device_properties(device)
        l2 = int(getattr(props, 'L2_cache_size', 0) or 40 << 20)
        self._buf = torch.empty(l2 * 2, dtype=torch.uint8, device=device)
        self._v = 0

    def flush(self):
        self._v = 255 - self._v
        self._buf.fill_(self._v)


def time_kernel(fn, warmup, repeat, flusher):
    """Median CUDA-event ms over `repeat` runs, L2 flushed between runs."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeat):
        flusher.flush()
        torch.cuda.synchronize()
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def make_page_table(kv_lens, num_pages, block_size=BLOCK_SIZE, gen=None):
    """Random non-contiguous page tables, disjoint across batch rows (no
    cross-request page sharing: fill_kv_cache has no cross-batch ordering)."""
    rows = [(kv + block_size - 1) // block_size for kv in kv_lens]
    width = max(rows)
    table = torch.zeros(len(kv_lens), width, dtype=torch.int64)
    need = sum(rows)
    if need <= num_pages:
        pool = torch.randperm(num_pages, generator=gen)
    else:
        # Smaller smoke pools: wrap with replacement per row (still paged).
        pool = None
    start = 0
    for i, n in enumerate(rows):
        if pool is not None:
            table[i, :n] = pool[start:start + n]
            start += n
        else:
            table[i, :n] = torch.randint(num_pages, (n, ), generator=gen)
    return table.cuda()


def case_fill_prefill(cfg, q_len, batch, num_pages, gen, kv_len=4096):
    """Shared inputs for fill_kv_cache prefill (same for both layouts)."""
    kv_lens = [kv_len] * batch
    q_lens = torch.tensor([q_len] * batch).cuda()
    q_start = q_lens.cumsum(0) - q_lens
    kv_seqlens = torch.tensor(kv_lens).cuda()
    tokens = q_len * batch
    k_states = torch.randn(tokens, cfg['kv_heads'], cfg['head_dim'],
                           dtype=torch.bfloat16, device='cuda')
    v_states = torch.randn_like(k_states)
    boff = make_page_table(kv_lens, num_pages, gen=gen)

    def runner(views):
        kc, vc = views

        def run():
            fill_kv_cache(k_states, v_states, kc, vc, q_start, q_lens, kv_seqlens, q_len, boff)

        return run

    return runner


def case_fill_decode(cfg, batch, num_pages, gen, kv_len=None):
    """Shared inputs for fill_kv_cache decode (one token per request).

    Decode fill writes exactly one token per request regardless of kv_len, so
    tables are sized to stay disjoint within the pool (fill has no cross-batch
    page ordering)."""
    if kv_len is None:
        kv_len = max(BLOCK_SIZE, (num_pages // batch) * BLOCK_SIZE)
    kv_lens = [kv_len] * batch
    q_lens = torch.ones(batch, dtype=torch.int64).cuda()
    q_start = torch.zeros(batch, dtype=torch.int64).cuda()
    kv_seqlens = torch.tensor(kv_lens).cuda()
    k_states = torch.randn(batch, cfg['kv_heads'], cfg['head_dim'],
                           dtype=torch.bfloat16, device='cuda')
    v_states = torch.randn_like(k_states)
    boff = make_page_table(kv_lens, num_pages, gen=gen)

    def runner(views):
        kc, vc = views

        def run():
            fill_kv_cache(k_states, v_states, kc, vc, q_start, q_lens, kv_seqlens, 1, boff)

        return run

    return runner


def case_paged_attention(cfg, batch, kv_len, num_pages, gen):
    """Shared inputs for Triton paged attention decode."""
    kv_lens = [kv_len] * batch
    q = torch.randn(batch, cfg['q_heads'], cfg['head_dim'], dtype=torch.bfloat16, device='cuda')
    seqlens = torch.tensor(kv_lens).cuda()
    boff = make_page_table(kv_lens, num_pages, gen=gen)

    def runner(views):
        kc, vc = views

        def run():
            flash_attn_with_kvcache(q, kc, vc, seqlens, boff)

        return run

    return runner


def case_flatten(cfg, flatten_kv_layout, num_pages, gen, batch=4, seqlen=2048):
    """Shared inputs for flatten_kv_cache gather (FA3/MLA prefill path)."""
    kv_lens = [seqlen] * batch
    seqlens_t = torch.tensor(kv_lens).cuda()
    boff = make_page_table(kv_lens, num_pages, gen=gen)

    def runner(views):
        kc, vc = views

        def run():
            flatten_kv_cache(kc, vc, seqlens_t, boff, flatten_kv_layout=flatten_kv_layout)

        return run

    return runner


TAIL_ROWS = 5  # kpool+1 ring rows per state slot (glm5_next convention)
TAIL_DIM = 1408  # 128 x 11 layers of one tail spec
TAIL_SPEC_BYTES = TAIL_ROWS * TAIL_DIM * 2


def bench_kpool(batch, mode, num_units=4096, pool_size=4):
    """kpool tail read/write: contiguous vs gcd-strided (build_unified_state_view) pools.

    mode: 'contig' for a dense pool, else a shape name whose block_bytes sets
    the gcd-strided pool (g = gcd(B, sigma)).
    """
    slot_shape = (TAIL_ROWS, TAIL_DIM)
    slot_bytes = 2 * TAIL_SPEC_BYTES
    if mode == 'contig':
        keys = torch.zeros((num_units, *slot_shape), dtype=torch.bfloat16, device='cuda')
        scores = torch.zeros_like(keys)
    else:
        block_bytes = SHAPES[mode]['block_bytes']
        g = math.gcd(block_bytes, slot_bytes)
        raw = torch.zeros((num_units - 1) * g + slot_bytes, dtype=torch.uint8, device='cuda')
        keys = build_unified_state_view(raw,
                                        g_bytes=g,
                                        slot_shape=slot_shape,
                                        dtype=torch.bfloat16,
                                        num_units=num_units)
        scores = build_unified_state_view(raw,
                                          g_bytes=g,
                                          slot_shape=slot_shape,
                                          dtype=torch.bfloat16,
                                          num_units=num_units,
                                          intra_slot_offset_bytes=TAIL_SPEC_BYTES)

    state_ids = torch.randint(0, num_units, (batch, ), dtype=torch.int64, device='cuda')
    kv_seqlens = torch.randint(1024, 4096, (batch, ), device='cuda')
    history = kv_seqlens - 1
    new_k = torch.randn(batch, TAIL_DIM, dtype=torch.bfloat16, device='cuda')
    new_s = torch.randn_like(new_k)
    q_seqlens = torch.ones(batch, dtype=torch.int64, device='cuda')
    cu_q = q_seqlens.cumsum(0)

    def read():
        read_raw_tail(keys, scores, state_ids, history, pool_size)

    def write():
        write_raw_ring(keys, scores, new_k, new_s, state_ids, history, q_seqlens, cu_q)

    return read, write


def bench_tilelang(cfg, packed, page_major, num_pages, layer, batch=64, topk=2048):
    """TileLang sparse decode: layer-major storage rows vs page-major index mapping.

    heads=64, topk=2048, block_I=64, num_stages=1 (SM80 smem limit).
    """
    import tilelang  # noqa: F401  (import guards availability)

    from lmdeploy.pytorch.kernels.cuda.tilelang_sparse_mla import sparse_mla_fwd

    kv_heads, head_dim = cfg['kv_heads'], cfg['head_dim']
    assert kv_heads == 1 and head_dim == 512
    d = head_dim
    page_stride = cfg['num_layers'] * BLOCK_SIZE * d  # elems between pages
    layer_stride = BLOCK_SIZE * d  # elems between layers within a page
    rows_per_layer = num_pages * BLOCK_SIZE
    pool_rows = num_pages * (page_stride // d)

    def make_storage(pool_bytes):
        """Whole-pool contiguous row storage (pool_rows, 1, d); the layer
        offset folds into the index mapping (row = page*704 + layer*64 + slot)."""
        flat = pool_bytes.view(torch.bfloat16)
        storage = torch.as_strided(flat, (pool_rows, 1, d), (d, d, 1))
        assert storage.is_contiguous()
        return storage

    k_l = packed.tensor_views[0][layer]  # (pages, 64, 1, 512), contiguous
    pm_pool = page_major.pools[0].tensor  # uint8 (pages, page_bytes)
    stor_l = k_l.view(rows_per_layer, 1, d)
    stor_p = make_storage(pm_pool)
    b_ids = torch.randint(0, num_pages, (batch, topk), dtype=torch.int64, device='cuda')
    rem = torch.randint(0, BLOCK_SIZE, (batch, topk), dtype=torch.int64, device='cuda')
    idx_l = (b_ids * BLOCK_SIZE + rem).to(torch.int32)
    # page-major row: byte = b*page_stride + layer*layer_stride + rem*d, in d-elem rows
    idx_p = (b_ids * (page_stride // d) + layer * (layer_stride // d) + rem).to(torch.int32)
    q = torch.randn(batch, 64, d, dtype=torch.bfloat16, device='cuda') * 0.3
    scale = 128 ** -0.5
    kernel = sparse_mla_fwd_nope(heads=64,
                                 dim=512,
                                 topk=topk,
                                 sm_scale=scale,
                                 block_I=64,
                                 num_stages=1,
                                 threads=256)

    def launch(storage, indices):
        return kernel(q[None], storage[None], indices[:, None, :][None])[0]

    # Sanity: identical storage bytes must give identical outputs.
    torch.cuda.synchronize()
    o_l = launch(stor_l, idx_l)
    o_p = launch(stor_p, idx_p)
    torch.cuda.synchronize()
    diff = (o_l.float() - o_p.float()).abs().max().item()
    if diff != 0.0:
        raise RuntimeError(f'tilelang layer/page outputs differ on identical bytes: max diff {diff}')

    return (lambda: launch(stor_l, idx_l)), (lambda: launch(stor_p, idx_p))


def run_shape(shape_name, num_pages, warmup, repeat, device):
    cfg, packed, page_major, raw_pool = build_allocations(shape_name, num_pages, device)
    gen = torch.Generator().manual_seed(hash(shape_name) % (2**31))
    flusher = L2Flusher(device)
    lm_k = packed.tensor_views[0]  # k spec views: (layers, pages, 64, H, D)
    lm_v = packed.tensor_views[1]
    pm_k = page_major.tensor_views[0]
    pm_v = page_major.tensor_views[1]
    rows = []

    def record(kernel, case, fn_lm, fn_pm):
        t_lm = time_kernel(fn_lm, warmup, repeat, flusher)
        t_pm = time_kernel(fn_pm, warmup, repeat, flusher)
        ratio = t_lm / t_pm * 100.0 if t_pm > 0 else float('inf')
        rows.append({
            'kernel': kernel,
            'case': case,
            'layer_major_ms': round(t_lm, 4),
            'page_major_ms': round(t_pm, 4),
            'ratio_pct': round(ratio, 2),
            'pass': ratio >= PASS_RATIO * 100,
        })

    for batch, q_len in ((1, 1024), (4, 1024), (1, 4096), (4, 4096)):
        runner = case_fill_prefill(cfg, q_len, batch, num_pages, gen)
        record('fill_kv_cache_prefill', f'b{batch}_q{q_len}',
               runner((lm_k[0], lm_v[0])), runner((pm_k[0], pm_v[0])))
    for batch in (64, 256):
        runner = case_fill_decode(cfg, batch, num_pages, gen)
        record('fill_kv_cache_decode', f'b{batch}',
               runner((lm_k[0], lm_v[0])), runner((pm_k[0], pm_v[0])))
    # Triton paged attention decode and plain flatten require v_head_dim > 0;
    # glm5's MLA (shared KV, v_head_dim=0) uses tilelang / dedicated gather paths.
    if cfg['kv_heads'] > 1:
        for batch in (64, 256):
            for kv_len in (2048, 8192):
                runner = case_paged_attention(cfg, batch, kv_len, num_pages, gen)
                record('paged_attention_decode', f'b{batch}_kv{kv_len}',
                       runner((lm_k[0], lm_v[0])), runner((pm_k[0], pm_v[0])))
        for layout in ('hsd', 'shd'):
            runner = case_flatten(cfg, layout, num_pages, gen)
            record('flatten_kv_cache', f'{layout}_b4_s2048',
                   runner((lm_k[0], lm_v[0])), runner((pm_k[0], pm_v[0])))
    for batch in (64, 256):
        for op in ("read", "write"):
            read_c, write_c = bench_kpool(batch, 'contig')
            read_g, write_g = bench_kpool(batch, shape_name)
            fnc, fng = (read_c, read_g) if op == 'read' else (write_c, write_g)
            record(f'kpool_tail_{op}', f'b{batch}_contig_vs_gcd', fnc, fng)
    if shape_name == 'glm5_tp1':
        mir = all(torch.equal(p[0], l[0]) for p, l in zip(page_major.tensor_views, packed.tensor_views))
        print('mirror before tilelang:', mir, flush=True)
        fn_lm, fn_pm = bench_tilelang(cfg, packed, page_major, num_pages, layer=0)
        record('tilelang_sparse_decode', f'heads64_topk{2048}_ns1_b64', fn_lm, fn_pm)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--gpu-shapes', choices=list(SHAPES) + ['all'], default='all')
    ap.add_argument('--pages', type=int, default=512)
    ap.add_argument('--repeat', type=int, default=5)
    ap.add_argument('--warmup', type=int, default=3)
    ap.add_argument('--json', type=str, default=None)
    args = ap.parse_args()

    torch.manual_seed(0)
    device = 'cuda'
    names = list(SHAPES) if args.gpu_shapes == 'all' else [args.gpu_shapes]
    results = {}
    for name in names:
        pages_per_block = {'qwen3_5_tp1': 12, 'qwen3_next_tp1': 24, 'glm5_tp1': 198}[name]
        print(f'=== {name}: {args.pages} pages, '
              f'page {SHAPES[name]["block_bytes"] // pages_per_block >> 10} KiB ===', flush=True)
        results[name] = run_shape(name, args.pages, args.warmup, args.repeat, device)
        for row in results[name]:
            flag = 'PASS' if row['pass'] else 'FAIL'
            print(f"[{flag}] {row['kernel']:26s} {row['case']:22s} "
                  f"lm={row['layer_major_ms']:9.4f} ms  pm={row['page_major_ms']:9.4f} ms  "
                  f"ratio={row['ratio_pct']:7.2f}%", flush=True)

    if args.json:
        with open(args.json, 'w') as f:
            json.dump(results, f, indent=2)
        print(f'wrote {args.json}')


if __name__ == '__main__':
    main()
