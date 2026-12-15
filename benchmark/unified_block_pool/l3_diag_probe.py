#!/usr/bin/env python3
"""L3 diagnostic probe: why does unified admit fewer concurrent seqs than off?

Runs the saturated workloads (S1/S2 configs) for LMDEPLOY_UNIFIED_POOL=off and
=auto with a 20 ms sampler that records, read-only:
  - num_running / num_waiting
  - per RUNNING seq: logical block count, num_all_ids, max_new_tokens
  - pool page split by holder kind (seq vs trie-only) via the pool's per-page holder dicts
    (unified) or LogicalMemory.phy_map (off)
  - free_kv_pages, repurposable empty blocks, state-manager runtime bank state
  - smoking-gun count: samples where num_waiting > 0 but free_kv_pages covers
    the longest waiting request
Counters: BlockTrie.evict / kv_lifecycle.evict / checkpoint evict call counts
(monkeypatched in the worker process only).

No production code is modified.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

DEFAULT_MODEL = (
    '/nvme/tianzhongbo/cache/huggingface/hub/models--Qwen--Qwen3.5-4B/'
    'snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
)

LONG_BASE = (
    'In distributed systems and GPU kernel engineering, memory bandwidth, cache '
    'locality, and predictable scheduling determine steady-state serving throughput. '
    'Paged KV cache managers trade allocation granularity against fragmentation. '
)


def _make_mixed_prompts(count: int, long_frac: float) -> list[str]:
    n_long = max(0, min(count, round(count * long_frac)))
    prompts: list[str] = []
    for i in range(count):
        if i < n_long:
            repeats = 22 + (i % 11)
            prompts.append(
                f'Case #{i}: ' + (LONG_BASE * repeats)
                + f' Given case {i}, summarize the three key bottlenecks in one sentence.')
        else:
            topics = [
                'mutex vs semaphore', 'TLB locality', 'kernel fusion', 'quantization',
                'speculative decoding', 'prefix caching', 'memory pooling', 'scheduling',
                'thread pools', 'GPU clocks', 'NUMA effects', 'attention kernels',
            ]
            t = topics[i % len(topics)]
            prompts.append(
                f'Item {i}: briefly explain {t} and give one practical trade-off for workload {i}.')
    return prompts


class _DiagSampler(threading.Thread):
    """Read-only sampler for admission diagnostics."""

    def __init__(self, engine, block_size: int, dcp: int, usable_blocks: int,
                 interval_s: float = 0.02):
        super().__init__(daemon=True)
        from lmdeploy.pytorch.messages import MessageStatus
        from lmdeploy.pytorch.paging.block_pool import pool as _pool_mod
        self._MessageStatus = MessageStatus
        self._seq_kind = _pool_mod.HOLDER_KIND_SEQ
        self._trie_kind = _pool_mod.HOLDER_KIND_TRIE
        self._kinds, self._num_kinds = _pool_mod._KINDS, _pool_mod._NUM_KINDS
        self._sched = engine.scheduler
        self._tokens_per_block = block_size * dcp
        self._block_size = block_size
        self._usable_blocks = usable_blocks
        self._interval = interval_s
        self.stop_flag = False
        self.samples = 0
        self.errors = 0
        self.first_error: str | None = None
        self.records: list[dict] = []
        # Monotone aggregates
        self.max_running = 0
        self.max_waiting = 0
        self.live_tokens_peak = 0
        self.live_pages_peak = 0
        self.cache_only_pages_peak = 0
        self.seq_pages_peak = 0
        self.min_free_while_waiting = None
        self.room_but_blocked = 0
        self.samples_while_waiting = 0
        self.bank_demands_history: list[dict] = []
        self.free_runtime_slots_min = None
        self.allocator_free_min = None

    def run(self) -> None:
        sched = self._sched
        MS = self._MessageStatus
        while not self.stop_flag:
            try:
                alloc = sched.block_manager.allocator.get_phy_allocator('gpu')
                free_pages = alloc.get_num_free_blocks()
                running = list(sched.seq_manager.get_sequences(MS.RUNNING).values())
                waiting = list(sched.seq_manager.get_sequences(MS.WAITING).values())
                num_run, num_wait = len(running), len(waiting)

                live_pages = 0
                live_tokens = 0
                run_page_set: set[int] = set()
                for seq in running:
                    lb = seq.logical_blocks
                    live_pages += len(lb)
                    live_tokens += seq.num_all_ids
                # Off-mode physical pages of running seqs via LogicalMemory
                seq_pages_phys = None
                try:
                    import numpy as np
                    log_mem = sched.block_manager.allocator._log_mem
                    gpu_offset = sched.block_manager.allocator._cpu_mem_offset
                    all_addrs = np.concatenate(
                        [np.asarray(s.logical_blocks, dtype=np.int64) for s in running]) \
                        if running else np.empty(0, dtype=np.int64)
                    if all_addrs.size:
                        # logical GPU addresses index phy rows [0, num_gpu_blocks)
                        phy = log_mem.phy_map[all_addrs]
                        seq_pages_phys = set(int(p) for p in phy.tolist())
                except Exception:
                    seq_pages_phys = None

                cache_only_pages = None
                seq_only_pages = None
                repurposable = None
                pool = getattr(sched, 'block_pool', None)
                if pool is not None and getattr(pool.geometry, 'unified', False):
                    seq_only_pages = cache_only_pages = 0
                    kinds_of = self._kinds
                    for row in pool._view:
                        kinds = {kinds_of[k] for k in range(self._num_kinds) if row[k]}
                        if not kinds:
                            continue
                        seq_only_pages += self._seq_kind in kinds
                        cache_only_pages += self._trie_kind in kinds and self._seq_kind not in kinds
                    try:
                        repurposable = int(sum(pool._repurposable_empty_counts().values()))
                    except Exception:
                        repurposable = None
                elif seq_pages_phys is not None:
                    used = int(self._usable_blocks - free_pages)
                    cache_only_pages = max(0, used - len(seq_pages_phys))
                    seq_only_pages = len(seq_pages_phys)

                # State manager (unified SSM joint admission)
                sm = sched.state_manager
                bank_demands = None
                free_runtime_slots = None
                state_allocator_free = None
                try:
                    if hasattr(sm, 'runtime_bank_demands'):
                        bank_demands = {k: int(v) for k, v in sm.runtime_bank_demands().items()}
                        free_runtime_slots = int(sm.get_num_free_runtime_slots())
                        state_allocator_free = int(sm.allocator.get_num_free())
                except Exception:
                    pass

                # smoking gun: waiting exists but free space covers longest waiting seq
                blocked_sample = False
                if num_wait > 0:
                    self.samples_while_waiting += 1
                    longest_waiting_tokens = max(s.num_all_ids for s in waiting)
                    need_blocks = math.ceil(longest_waiting_tokens / self._block_size)
                    if free_pages >= need_blocks:
                        blocked_sample = True
                        self.room_but_blocked += 1
                    if self.min_free_while_waiting is None:
                        self.min_free_while_waiting = free_pages
                    else:
                        self.min_free_while_waiting = min(self.min_free_while_waiting, free_pages)

                if bank_demands:
                    self.bank_demands_history.append(bank_demands)
                if free_runtime_slots is not None:
                    self.free_runtime_slots_min = free_runtime_slots \
                        if self.free_runtime_slots_min is None \
                        else min(self.free_runtime_slots_min, free_runtime_slots)
                if state_allocator_free is not None:
                    self.allocator_free_min = state_allocator_free \
                        if self.allocator_free_min is None \
                        else min(self.allocator_free_min, state_allocator_free)

                self.max_running = max(self.max_running, num_run)
                self.max_waiting = max(self.max_waiting, num_wait)
                self.live_tokens_peak = max(self.live_tokens_peak, live_tokens)
                self.live_pages_peak = max(self.live_pages_peak, live_pages)
                if cache_only_pages is not None:
                    self.cache_only_pages_peak = max(self.cache_only_pages_peak, cache_only_pages)
                if seq_only_pages is not None:
                    self.seq_pages_peak = max(self.seq_pages_peak, seq_only_pages)

                if len(self.records) < 4000:
                    self.records.append({
                        't': round(time.perf_counter(), 4),
                        'running': num_run,
                        'waiting': num_wait,
                        'free_kv_pages': int(free_pages),
                        'live_pages_running': int(live_pages),
                        'live_tokens_running': int(live_tokens),
                        'cache_only_pages': cache_only_pages,
                        'seq_pages': seq_only_pages,
                        'repurposable_empty': repurposable,
                        'bank_demands': bank_demands,
                        'free_runtime_slots': free_runtime_slots,
                        'state_alloc_free': state_allocator_free,
                        'room_but_blocked': blocked_sample,
                    })
            except Exception as e:
                self.errors += 1
                if self.first_error is None:
                    self.first_error = repr(e)
            self.samples += 1
            time.sleep(self._interval)


def _install_evict_counters(engine) -> dict:
    """Wrap trie/lifecycle evict methods with call counters (worker-local)."""
    counters = {'trie_evict': 0, 'kv_lifecycle_evict': 0, 'ckpt_evict': 0,
                'ckpt_frozen_evict': 0, 'ckpt_nonfrozen_evict': 0}
    sched = engine.scheduler
    trie = sched.block_trie

    orig_trie = trie.evict

    def trie_evict(n):
        counters['trie_evict'] += 1
        return orig_trie(n)
    trie.evict = trie_evict

    kl = getattr(trie, '_kv_lifecycle', None)
    if kl is not None and hasattr(kl, 'evict'):
        orig_kl = kl.evict

        def kl_evict(n):
            counters['kv_lifecycle_evict'] += 1
            return orig_kl(n)
        kl.evict = kl_evict

    sc = getattr(trie, 'state_checkpoints', None)
    for name, key in (('evict', 'ckpt_evict'),
                      ('evict_frozen_checkpoints', 'ckpt_frozen_evict'),
                      ('evict_non_frozen_checkpoints', 'ckpt_nonfrozen_evict')):
        fn = getattr(sc, name, None)
        if fn is None:
            continue
        orig = fn

        def make(orig, key):
            def wrapped(n):
                counters[key] += 1
                return orig(n)
            return wrapped
        setattr(sc, name, make(orig, key))
    return counters


def _run_worker(args: argparse.Namespace) -> dict:
    import torch

    from lmdeploy.api import pipeline
    from lmdeploy.messages import GenerationConfig, PytorchEngineConfig
    engine_config = PytorchEngineConfig(
        tp=1,
        max_batch_size=args.max_batch_size,
        cache_max_entry_count=args.budget,
        enable_prefix_caching=True,
        block_size=64,
        session_len=4096,
    )
    with pipeline(args.model, backend_config=engine_config, log_level='WARNING') as pipe:
        engine = pipe.async_engine.engine
        cache_cfg = engine.cache_config
        usable_blocks = cache_cfg.num_gpu_blocks - cache_cfg.num_reserved_gpu_blocks
        usable_tokens = usable_blocks * cache_cfg.block_size * cache_cfg.dcp

        pipe(['Hello'], gen_config=GenerationConfig(max_new_tokens=4, do_sample=False))
        counters = _install_evict_counters(engine)

        prompts = _make_mixed_prompts(args.concurrency, args.long_frac)
        sampler = _DiagSampler(engine, cache_cfg.block_size, cache_cfg.dcp, usable_blocks)
        sampler.start()
        cfg = GenerationConfig(max_new_tokens=args.decode_tokens, do_sample=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        responses = pipe(prompts, gen_config=cfg)
        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        sampler.stop_flag = True
        sampler.join(timeout=2)

        finish_reasons = [getattr(r, 'finish_reason', None) for r in responses]
        rejected = sum(1 for fr in finish_reasons if fr in ('error', 'abort'))
        completed = sum(1 for r in responses
                        if getattr(r, 'finish_reason', None) in ('stop', 'length'))
        gen_toks = sum(r.generate_token_len or 0 for r in responses)

        result = {
            'mode_env': os.environ.get('LMDEPLOY_UNIFIED_POOL', 'auto'),
            'config': {
                'budget': args.budget,
                'concurrency': args.concurrency,
                'long_frac': args.long_frac,
                'decode_tokens': args.decode_tokens,
            },
            'usable_kv_tokens': int(usable_tokens),
            'num_gpu_blocks': int(cache_cfg.num_gpu_blocks),
            'num_reserved_gpu_blocks': int(cache_cfg.num_reserved_gpu_blocks),
            'max_batches': getattr(cache_cfg, 'max_batches', None),
            'unified_pool_enabled': bool(getattr(cache_cfg, 'unified_pool_enabled', False)),
            'elapsed_s': round(elapsed_s, 3),
            'gen_tok_per_s': round(gen_toks / elapsed_s, 2),
            'rejected': int(rejected),
            'completed': int(completed),
            'finish_reason_histogram': {
                str(fr): finish_reasons.count(fr) for fr in set(finish_reasons)
            },
            'sampler': {
                'samples': sampler.samples,
                'errors': sampler.errors,
                'first_error': sampler.first_error,
                'max_running': sampler.max_running,
                'max_waiting': sampler.max_waiting,
                'live_tokens_running_peak': sampler.live_tokens_peak,
                'live_pages_running_peak': sampler.live_pages_peak,
                'seq_pages_peak': sampler.seq_pages_peak,
                'cache_only_pages_peak': sampler.cache_only_pages_peak,
                'min_free_kv_pages_while_waiting': sampler.min_free_while_waiting,
                'samples_while_waiting': sampler.samples_while_waiting,
                'room_but_blocked_samples': sampler.room_but_blocked,
                'free_runtime_slots_min': sampler.free_runtime_slots_min,
                'state_allocator_free_min': sampler.allocator_free_min,
                'bank_demands_last': sampler.bank_demands_history[-1] if sampler.bank_demands_history else None,
            },
            'evict_counters': counters,
            'records': sampler.records,
        }
    return result


def _run_subprocess(mode: str, args: argparse.Namespace) -> dict:
    env = os.environ.copy()
    env['LMDEPLOY_UNIFIED_POOL'] = mode
    cmd = [sys.executable, str(Path(__file__).resolve()), '--worker',
           '--model', args.model,
           '--budget', str(args.budget),
           '--concurrency', str(args.concurrency),
           '--long-frac', str(args.long_frac),
           '--decode-tokens', str(args.decode_tokens)]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f'Worker mode={mode} failed (rc={proc.returncode}):\n'
                           f'STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith('__L3_DIAG__:'):
            return json.loads(line[len('__L3_DIAG__:'):])
    raise RuntimeError(f'No JSON marker in worker output:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--budget', type=float, default=0.04)
    parser.add_argument('--concurrency', type=int, default=256)
    parser.add_argument('--long-frac', type=float, default=0.5)
    parser.add_argument('--decode-tokens', type=int, default=64)
    parser.add_argument('--max-batch-size', type=int, default=512)
    parser.add_argument('--json-out', type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        res = _run_worker(args)
        print('__L3_DIAG__:' + json.dumps(res, ensure_ascii=False))
        return

    configs = [
        ('sat_b06_c128', dict(budget=0.06, concurrency=128, long_frac=0.5, decode_tokens=256)),
        ('sat_b04_c256', dict(budget=0.04, concurrency=256, long_frac=0.5, decode_tokens=64)),
    ]
    all_out = {}
    for name, cfg in configs:
        ns = argparse.Namespace(**{**vars(args), **cfg})
        off = _run_subprocess('off', ns)
        uni = _run_subprocess('auto', ns)
        all_out[name] = {'off': off, 'unified': uni}

        def brief(r):
            s = r['sampler']
            return {
                'usable_kv_tokens': r['usable_kv_tokens'],
                'max_running': s['max_running'],
                'max_waiting': s['max_waiting'],
                'live_tokens_running_peak': s['live_tokens_running_peak'],
                'cache_only_pages_peak': s['cache_only_pages_peak'],
                'seq_pages_peak': s['seq_pages_peak'],
                'min_free_while_waiting': s['min_free_kv_pages_while_waiting'],
                'room_but_blocked': f"{s['room_but_blocked_samples']}/{s['samples_while_waiting']}",
                'evict': r['evict_counters'],
                'bank_demands_last': s['bank_demands_last'],
                'free_runtime_slots_min': s['free_runtime_slots_min'],
                'state_alloc_free_min': s['state_allocator_free_min'],
                'gen_tok_per_s': r['gen_tok_per_s'],
                'rejected': r['rejected'],
            }

        print(f'\n=== DIAG {name} ===')
        print(f"{'metric':32s} {'off':>28s} {'unified':>28s}")
        bo, bu = brief(off), brief(uni)
        keys = sorted(set(bo) | set(bu))
        for k in keys:
            print(f'{k:32s} {str(bo.get(k)):>28s} {str(bu.get(k)):>28s}')

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(all_out, indent=2, ensure_ascii=False))
        print(f'\nJSON written to {args.json_out}')


if __name__ == '__main__':
    main()
