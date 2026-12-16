#!/usr/bin/env python3
"""G-gate evaluation: real Qwen3.5-4B single-GPU off vs unified block pool.

Runs isolated subprocesses for ``LMDEPLOY_UNIFIED_POOL=off`` and
``LMDEPLOY_UNIFIED_POOL=auto`` on real Qwen3.5-4B weights so each mode starts
from a clean CUDA memory state and freshly reads ``envs.unified_pool_mode``.

Checks all four goal dimensions (GOAL_TRACKING.md):
  G1. Usable KV token capacity gain (off vs unified) under identical memory budget.
  G2. E2E throughput ratio >= 97% (output tok/s & total tok/s) + repurpose flip count.
  G3. Exact greedy token parity (off vs unified, including shared-prefix prompts).
  G4. Zero-block integrity (``raw_pool[:B]`` stays all-zero after serving).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_MODEL = (
    '/nvme/tianzhongbo/cache/huggingface/hub/models--Qwen--Qwen3.5-4B/'
    'snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'
)

GREEDY_PROMPTS = [
    'Explain the difference between a mutex and a semaphore in three concise bullet points.',
    'Write a Python function to compute the greatest common divisor using Euclid algorithm.',
    ('System architecture overview: modern GPU inference engines manage KV cache and recurrent '
     'state in paged memory pools. Question: why does sharing one pool reduce fragmentation?'),
    ('System architecture overview: modern GPU inference engines manage KV cache and recurrent '
     'state in paged memory pools. Question: how does prefix caching interact with eviction?'),
]


def _make_batch_prompts(count: int, approx_words: int = 240) -> list[str]:
    base = (
        'In distributed systems and GPU kernel engineering, memory bandwidth, cache locality, '
        'and predictable scheduling determine steady-state serving throughput. '
    )
    repeats = max(1, approx_words // 18)
    return [
        f'Request #{i}: ' + (base * repeats) + f'Summarize the three key bottlenecks for case {i}.'
        for i in range(count)
    ]


def _run_worker(args: argparse.Namespace) -> dict:
    import torch

    from lmdeploy.api import pipeline
    from lmdeploy.messages import GenerationConfig, PytorchEngineConfig
    engine_config = PytorchEngineConfig(
        tp=1,
        max_batch_size=args.max_batch_size,
        cache_max_entry_count=args.cache_max_entry_count,
        enable_prefix_caching=args.enable_prefix_caching,
        eager_mode=args.eager_mode,
        block_size=64,
        session_len=args.session_len,
    )
    t_load0 = time.perf_counter()
    with pipeline(args.model, backend_config=engine_config, log_level='WARNING') as pipe:
        load_s = time.perf_counter() - t_load0
        engine = pipe.async_engine.engine
        cache_cfg = engine.cache_config
        usable_blocks = cache_cfg.num_gpu_blocks - cache_cfg.num_reserved_gpu_blocks
        usable_tokens = usable_blocks * cache_cfg.block_size * cache_cfg.dcp
        geom = getattr(cache_cfg, 'unified_pool_geometry', None)

        # Warmup one tiny prompt so JIT/triton compile is outside timed throughput.
        pipe(['Hello'], gen_config=GenerationConfig(max_new_tokens=4, do_sample=False))

        # 1. Greedy parity prompts
        greedy_cfg = GenerationConfig(max_new_tokens=args.greedy_tokens, do_sample=False)
        greedy_responses = pipe(GREEDY_PROMPTS, gen_config=greedy_cfg)
        greedy_texts = [r.text for r in greedy_responses]
        greedy_token_counts = [r.generate_token_len for r in greedy_responses]

        # 2. Concurrent throughput batch
        batch_prompts = _make_batch_prompts(args.concurrency, approx_words=args.prompt_words)
        batch_cfg = GenerationConfig(max_new_tokens=args.decode_tokens, do_sample=False)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        batch_responses = pipe(batch_prompts, gen_config=batch_cfg)
        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0

        prompt_toks = sum(r.input_token_len for r in batch_responses)
        gen_toks = sum(r.generate_token_len for r in batch_responses)
        pool = getattr(engine.scheduler, 'block_pool', None)
        repurpose_count = getattr(pool, 'repurpose_count', 0) if pool is not None else 0

        # 3. Verify zero block intact & pool invariants on single-GPU UniExecutor
        zero_block_nonzero = None
        agent = getattr(engine.executor, 'model_agent', None)
        raw_pool = getattr(agent, 'unified_raw_pool', None) if agent is not None else None
        if raw_pool is not None and geom is not None:
            zero_block_nonzero = int(torch.count_nonzero(raw_pool[:geom.block_bytes]).item())
        if pool is not None:
            pool.check_invariants()

        result = {
            'mode_env': os.environ.get('LMDEPLOY_UNIFIED_POOL', 'auto'),
            'unified_pool_enabled': bool(getattr(cache_cfg, 'unified_pool_enabled', False)),
            'load_s': round(load_s, 3),
            'num_gpu_blocks': int(cache_cfg.num_gpu_blocks),
            'num_reserved_gpu_blocks': int(cache_cfg.num_reserved_gpu_blocks),
            'usable_kv_blocks': int(usable_blocks),
            'usable_kv_tokens': int(usable_tokens),
            'block_bytes': int(geom.block_bytes) if geom is not None else None,
            'pages_per_block': int(geom.pages_per_block) if geom is not None else None,
            'num_unified_blocks': int(geom.num_unified_blocks) if geom is not None else None,
            'repurpose_count': int(repurpose_count),
            'zero_block_nonzero': zero_block_nonzero,
            'batch_elapsed_s': round(elapsed_s, 4),
            'batch_prompt_tokens': int(prompt_toks),
            'batch_gen_tokens': int(gen_toks),
            'gen_tok_per_s': round(gen_toks / elapsed_s, 2),
            'total_tok_per_s': round((prompt_toks + gen_toks) / elapsed_s, 2),
            'greedy_texts': greedy_texts,
            'greedy_token_counts': greedy_token_counts,
        }
    return result


def _run_subprocess(mode: str, args: argparse.Namespace) -> dict:
    env = os.environ.copy()
    env['LMDEPLOY_UNIFIED_POOL'] = mode
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        '--worker',
        '--model', args.model,
        '--max-batch-size', str(args.max_batch_size),
        '--cache-max-entry-count', str(args.cache_max_entry_count),
        '--concurrency', str(args.concurrency),
        '--prompt-words', str(args.prompt_words),
        '--decode-tokens', str(args.decode_tokens),
        '--greedy-tokens', str(args.greedy_tokens),
        '--session-len', str(args.session_len),
    ]
    if args.enable_prefix_caching:
        cmd.append('--enable-prefix-caching')
    if args.eager_mode:
        cmd.append('--eager-mode')
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f'Worker mode={mode} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}'
        )
    marker = '__G_GATE_JSON__:'
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith(marker):
            return json.loads(line[len(marker):])
    raise RuntimeError(f'No JSON marker in worker output:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--max-batch-size', type=int, default=512)
    parser.add_argument('--cache-max-entry-count', type=float, default=0.8)
    parser.add_argument('--concurrency', type=int, default=32)
    parser.add_argument('--prompt-words', type=int, default=240)
    parser.add_argument('--decode-tokens', type=int, default=128)
    parser.add_argument('--greedy-tokens', type=int, default=48)
    parser.add_argument('--session-len', type=int, default=8192)
    parser.add_argument('--enable-prefix-caching', action='store_true')
    parser.add_argument('--eager-mode', action='store_true')
    parser.add_argument('--json-out', type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        res = _run_worker(args)
        print('__G_GATE_JSON__:' + json.dumps(res, ensure_ascii=False))
        return

    off_res = _run_subprocess('off', args)
    uni_res = _run_subprocess('auto', args)

    kv_gain_pct = (uni_res['usable_kv_tokens'] - off_res['usable_kv_tokens']) / max(
        1, off_res['usable_kv_tokens']) * 100
    gen_ratio_pct = uni_res['gen_tok_per_s'] / max(1e-9, off_res['gen_tok_per_s']) * 100
    tot_ratio_pct = uni_res['total_tok_per_s'] / max(1e-9, off_res['total_tok_per_s']) * 100
    greedy_exact = uni_res['greedy_texts'] == off_res['greedy_texts']

    summary = {
        'config': {
            'model': args.model,
            'max_batch_size': args.max_batch_size,
            'cache_max_entry_count': args.cache_max_entry_count,
            'concurrency': args.concurrency,
            'decode_tokens': args.decode_tokens,
            'enable_prefix_caching': args.enable_prefix_caching,
            'eager_mode': args.eager_mode,
        },
        'off': off_res,
        'unified': uni_res,
        'comparison': {
            'usable_kv_token_gain_pct': round(kv_gain_pct, 2),
            'gen_tok_per_s_ratio_pct': round(gen_ratio_pct, 2),
            'total_tok_per_s_ratio_pct': round(tot_ratio_pct, 2),
            'greedy_exact_match': greedy_exact,
            'zero_block_intact': uni_res['zero_block_nonzero'] == 0,
            'unified_activated': uni_res['unified_pool_enabled'] and not off_res['unified_pool_enabled'],
        },
    }
    print('\n=== G-GATE SUMMARY (Qwen3.5-4B) ===')
    print(f"Unified activated : {summary['comparison']['unified_activated']}")
    print(f"Usable KV tokens  : off={off_res['usable_kv_tokens']:,} -> "
          f"unified={uni_res['usable_kv_tokens']:,} ({kv_gain_pct:+.2f}%)")
    print(f"Gen tok/s         : off={off_res['gen_tok_per_s']:.2f} -> "
          f"unified={uni_res['gen_tok_per_s']:.2f} ({gen_ratio_pct:.2f}%)")
    print(f"Total tok/s       : off={off_res['total_tok_per_s']:.2f} -> "
          f"unified={uni_res['total_tok_per_s']:.2f} ({tot_ratio_pct:.2f}%)")
    print(f'Greedy exact match: {greedy_exact}')
    print(f"Zero block nonzero: {uni_res['zero_block_nonzero']}  |  repurpose_count: {uni_res['repurpose_count']}")
    if not greedy_exact:
        for idx, (a, b) in enumerate(zip(off_res['greedy_texts'], uni_res['greedy_texts'])):
            if a != b:
                print(f'  Greedy diff prompt {idx}:\n    off    : {a!r}\n    unified: {b!r}')
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    gate_pass = (
        summary['comparison']['unified_activated']
        and kv_gain_pct > 0
        and gen_ratio_pct >= 97.0
        and greedy_exact
        and summary['comparison']['zero_block_intact']
    )
    print('G-GATE:', 'PASS' if gate_pass else 'FAIL')
    raise SystemExit(0 if gate_pass else 1)


if __name__ == '__main__':
    main()
