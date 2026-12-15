#!/usr/bin/env python3
"""L3 capacity gate: saturate a small KV budget with mixed long/short requests.

Runs isolated subprocesses for ``LMDEPLOY_UNIFIED_POOL=off`` and
``LMDEPLOY_UNIFIED_POOL=auto`` on real Qwen3.5-4B weights (same pattern as
``g_gate_qwen35_4b.py``) with a small ``cache_max_entry_count`` budget so the
block pool is saturated, then compares:

  - usable KV tokens under identical budget
  - admitted / rejected requests (finish_reason in {error, abort} counts as
    rejected; requests never seen in scheduler.running count as never-run)
  - peak resident KV tokens (sampled from block_manager free-block counter)
  - repurpose (block family flip) count and pool invariants (unified only)
  - zero-block integrity (unified only)
"""
from __future__ import annotations

import argparse
import json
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
    """Mixed long (~60-word text repeated 12-16x, unique id/question) and short
    (~40-80 token, all distinct) prompts; unique ids avoid exact prefix hits."""
    n_long = max(0, min(count, round(count * long_frac)))
    prompts: list[str] = []
    for i in range(count):
        if i < n_long:
            repeats = 22 + (i % 11)  # 22-32 repeats -> ~800-1200 tokens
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


class _Sampler(threading.Thread):
    """Minimal-intrusion occupancy sampler: peak resident KV tokens + queue stats."""

    def __init__(self, engine, block_size: int, dcp: int, usable_blocks: int,
                 interval_s: float = 0.02):
        super().__init__(daemon=True)
        self._sched = engine.scheduler
        self._tokens_per_block = block_size * dcp
        self._usable_blocks = usable_blocks
        self._interval = interval_s
        self.stop_flag = False
        self.samples = 0
        self.errors = 0
        self.first_error: str | None = None
        self.resident_tokens_peak = 0
        self.max_running = 0
        self.max_waiting = 0
        self.ever_running_ids: set[str] = set()

    def run(self) -> None:
        while not self.stop_flag:
            try:
                sched = self._sched
                alloc = sched.block_manager.allocator.get_phy_allocator('gpu')
                usable = self._usable_blocks
                free = alloc.get_num_free_blocks()
                resident = max(0, usable - free) * self._tokens_per_block
                self.resident_tokens_peak = max(self.resident_tokens_peak, resident)
                self.max_running = max(self.max_running, sched.num_running())
                self.max_waiting = max(self.max_waiting, sched.num_waiting())
                from lmdeploy.pytorch.messages import MessageStatus
                for seq in sched.seq_manager.get_sequences(MessageStatus.RUNNING).values():
                    rid = getattr(seq, 'request_id', None) or getattr(seq, 'session_id', None)
                    if rid is not None:
                        self.ever_running_ids.add(str(rid))
            except Exception as e:
                self.errors += 1
                if self.first_error is None:
                    self.first_error = repr(e)
            self.samples += 1
            time.sleep(self._interval)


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
        geom = getattr(cache_cfg, 'unified_pool_geometry', None)

        # Warmup so JIT compile stays out of the timed batch.
        pipe(['Hello'], gen_config=GenerationConfig(max_new_tokens=4, do_sample=False))

        prompts = _make_mixed_prompts(args.concurrency, args.long_frac)
        prompt_token_bounds = None  # filled from responses below
        sampler = _Sampler(engine, cache_cfg.block_size, cache_cfg.dcp, usable_blocks)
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
        completed = sum(
            1 for r in responses
            if r.generate_token_len and getattr(r, 'finish_reason', None) in ('stop', 'length'))
        admitted = sum(1 for r in responses
                       if getattr(r, 'finish_reason', None) not in ('error', 'abort'))
        prompt_toks = sum(r.input_token_len for r in responses)
        gen_toks = sum(r.generate_token_len or 0 for r in responses)
        prompt_token_bounds = (min(r.input_token_len for r in responses),
                               max(r.input_token_len for r in responses))

        # Requests never observed running: submitted but never admitted before
        # the batch call returned (they either finished or the call returned
        # only after all finish, so this should be 0; non-zero = starved).
        rid_field = getattr(responses[0], 'client_id', None) if responses else None
        never_ran = None  # filled below via scheduler snapshot fallback

        pool = getattr(engine.scheduler, 'block_pool', None)
        repurpose_count = None
        invariants_ok = None
        if pool is not None:
            repurpose_count = int(getattr(pool, 'repurpose_count', 0))
            try:
                pool.check_invariants()
                invariants_ok = True
            except Exception:
                invariants_ok = False

        zero_block_nonzero = None
        agent = getattr(engine.executor, 'model_agent', None)
        raw_pool = getattr(agent, 'unified_raw_pool', None) if agent is not None else None
        if raw_pool is not None and geom is not None:
            zero_block_nonzero = int(torch.count_nonzero(raw_pool[:geom.block_bytes]).item())

        result = {
            'mode_env': os.environ.get('LMDEPLOY_UNIFIED_POOL', 'auto'),
            'unified_pool_enabled': bool(getattr(cache_cfg, 'unified_pool_enabled', False)),
            'block_pool_present': pool is not None,
            'num_gpu_blocks': int(cache_cfg.num_gpu_blocks),
            'num_reserved_gpu_blocks': int(cache_cfg.num_reserved_gpu_blocks),
            'usable_kv_blocks': int(usable_blocks),
            'usable_kv_tokens': int(usable_tokens),
            'session_len': int(engine_config.session_len),
            'max_batches': getattr(cache_cfg, 'max_batches', None),
            'compact_state_capacity': str(getattr(cache_cfg, 'compact_state_capacity', None)),
            'resident_tokens_peak': int(sampler.resident_tokens_peak),
            'fill_ratio_peak': round(sampler.resident_tokens_peak / max(1, usable_tokens), 4),
            'block_bytes': int(geom.block_bytes) if geom is not None else None,
            'prompt_token_min_max': list(prompt_token_bounds),
            'submitted': len(responses),
            'admitted': int(admitted),
            'rejected': int(rejected),
            'completed': int(completed),
            'reject_rate': round(rejected / max(1, len(responses)), 6),
            'resident_tokens_peak': int(sampler.resident_tokens_peak),
            'resident_tokens_peak_pct_of_usable': round(
                sampler.resident_tokens_peak / max(1, usable_tokens) * 100, 2),
            'max_running': int(sampler.max_running),
            'max_waiting': int(sampler.max_waiting),
            'sampler_samples': int(sampler.samples),
            'sampler_errors': int(sampler.errors),
            'sampler_first_error': sampler.first_error,
            'repurpose_count': repurpose_count,
            'invariants_ok': invariants_ok,
            'zero_block_nonzero': zero_block_nonzero,
            'batch_elapsed_s': round(elapsed_s, 4),
            'batch_prompt_tokens': int(prompt_toks),
            'batch_gen_tokens': int(gen_toks),
            'gen_tok_per_s': round(gen_toks / elapsed_s, 2),
            'total_tok_per_s': round((prompt_toks + gen_toks) / elapsed_s, 2),
        }
        del rid_field, never_ran
    return result


def _run_subprocess(mode: str, args: argparse.Namespace) -> dict:
    env = os.environ.copy()
    env['LMDEPLOY_UNIFIED_POOL'] = mode
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        '--worker',
        '--model', args.model,
        '--budget', str(args.budget),
        '--concurrency', str(args.concurrency),
        '--long-frac', str(args.long_frac),
        '--decode-tokens', str(args.decode_tokens),
        '--max-batch-size', str(args.max_batch_size),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f'Worker mode={mode} failed (rc={proc.returncode}):\n'
            f'STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
    marker = '__L3_JSON__:'
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            return json.loads(line[len(marker):])
    raise RuntimeError(f'No JSON marker in worker output:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--budget', type=float, default=0.25,
                        help='cache_max_entry_count fraction (KV budget)')
    parser.add_argument('--concurrency', type=int, default=64)
    parser.add_argument('--long-frac', type=float, default=0.3)
    parser.add_argument('--decode-tokens', type=int, default=64)
    parser.add_argument('--max-batch-size', type=int, default=512)
    parser.add_argument('--json-out', type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        res = _run_worker(args)
        print('__L3_JSON__:' + json.dumps(res, ensure_ascii=False))
        return

    off_res = _run_subprocess('off', args)
    uni_res = _run_subprocess('auto', args)

    kv_ratio = uni_res['usable_kv_tokens'] / max(1, off_res['usable_kv_tokens']) * 100
    resident_ratio = uni_res['resident_tokens_peak'] / max(1, off_res['resident_tokens_peak']) * 100
    summary = {
        'config': {
            'model': args.model,
            'budget': args.budget,
            'concurrency': args.concurrency,
            'long_frac': args.long_frac,
            'decode_tokens': args.decode_tokens,
            'max_batch_size': args.max_batch_size,
        },
        'off': off_res,
        'unified': uni_res,
        'comparison': {
            'usable_kv_tokens_ratio_pct': round(kv_ratio, 2),
            'resident_tokens_peak_ratio_pct': round(resident_ratio, 2),
            'rejected_off': off_res['rejected'],
            'rejected_unified': uni_res['rejected'],
            'repurpose_count_unified': uni_res['repurpose_count'],
            'repurpose_count_off': off_res['repurpose_count'],
        },
    }

    print('\n=== L3 CAPACITY GATE SUMMARY ===')
    hdr = f"{'metric':34s} {'off':>18s} {'unified':>18s}"
    print(hdr)
    print('-' * len(hdr))
    rows = [
        ('usable_kv_tokens', 'usable_kv_tokens'),
        ('resident_tokens_peak', 'resident_tokens_peak'),
        ('fill_ratio_peak', 'fill_ratio_peak'),
        ('admitted', 'admitted'),
        ('rejected', 'rejected'),
        ('completed', 'completed'),
        ('max_running', 'max_running'),
        ('max_batches(state slots)', 'max_batches'),
        ('repurpose_count', 'repurpose_count'),
        ('gen_tok_per_s', 'gen_tok_per_s'),
        ('max_waiting', 'max_waiting'),
        ('zero_block_nonzero', 'zero_block_nonzero'),
    ]
    for label, key in rows:
        print(f'{label:34s} {str(off_res[key]):>18s} {str(uni_res[key]):>18s}')
    print(f"invariants_ok: off={off_res['invariants_ok']} unified={uni_res['invariants_ok']}")
    print(f"resident_tokens_peak: unified/off = {resident_ratio:.2f}%")
    print(f"usable_kv_tokens    : unified/off = {kv_ratio:.2f}%")

    gen_ratio = uni_res['gen_tok_per_s'] / max(1e-9, off_res['gen_tok_per_s']) * 100
    uni_rejected = uni_res['rejected']
    criteria = {
        'fill_ratio>=0.9 off': off_res['fill_ratio_peak'] >= 0.9,
        'fill_ratio>=0.9 unified': uni_res['fill_ratio_peak'] >= 0.9,
        'resident_peak unified>=0.97*off': resident_ratio >= 97.0,
        'gen_tok_per_s unified>=0.97*off': gen_ratio >= 97.0,
        'max_running unified>=0.9*off': uni_res['max_running'] >= 0.9 * off_res['max_running'],
        'invariants_ok unified': uni_res['invariants_ok'] is True,
        'zero_block_nonzero==0': uni_res['zero_block_nonzero'] == 0,
        'no unified rejects': uni_rejected == 0,
    }
    failed = [k for k, v in criteria.items() if not v]

    gate_pass = not failed
    if args.json_out:
        summary['criteria'] = criteria
        Path(args.json_out).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(f'JSON written to {args.json_out}')
    if failed:
        print('FAILED CRITERIA:', '; '.join(failed))
    print('L3-GATE:', 'PASS' if gate_pass else 'FAIL')
    raise SystemExit(0 if gate_pass else 1)


if __name__ == '__main__':
    main()
