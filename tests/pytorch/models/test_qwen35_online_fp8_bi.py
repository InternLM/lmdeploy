# Copyright (c) OpenMMLab. All rights reserved.
"""Opt-in four-Hopper regression; set LMDEPLOY_TEST_QWEN35_BF16 to the native
35B-A3B checkpoint."""
import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize('depth', [0, 3], ids=['ar', 'mtp3'])
def test_online_moe_only_bi(depth):
    checkpoint = os.environ.get('LMDEPLOY_TEST_QWEN35_BF16')
    if not checkpoint:
        pytest.skip('requires the native Qwen3.5-35B-A3B BF16 checkpoint and four Hopper GPUs')
    # Isolate the engine's sticky CUDA policy from other pytest cases.
    subprocess.run([sys.executable, __file__, checkpoint, str(depth)], check=True, timeout=600,
                   env={**os.environ, 'LMDEPLOY_FP8_MOE_ONLY': '1', 'LMDEPLOY_ENABLE_BATCH_INVARIANT': '1'})


def worker_mode(worker):
    from lmdeploy.pytorch.backends.cuda.batch_invariant import is_batch_invariant_policy_enabled
    return worker.model_agent.backend_config.enable_batch_invariant, is_batch_invariant_policy_enabled()


async def compare(engine):
    from lmdeploy import GenerationConfig
    from lmdeploy.messages import ResponseType

    cfg = GenerationConfig(top_k=1, max_new_tokens=12, ignore_eos=True, logprobs=5)
    maker = engine._engine_loop.inputs_maker
    update = maker.update_running_seqs
    batches = []

    def track(rows, inputs):
        batches.append([row.session_id for row in rows])
        return update(rows, inputs)

    async def sample(sid, prompt):
        ids, scores = [], []
        async for out in engine.create_instance().async_stream_infer(sid, prompt, gen_config=cfg):
            assert out.status in (ResponseType.SUCCESS, ResponseType.FINISH)
            ids.extend(out.token_ids)
            scores.extend(out.logprobs or [])
        assert out.status == ResponseType.FINISH and len(scores) == len(ids) == 12
        assert all(t in row and len(row) >= 5 for t, row in zip(ids, scores))
        return ids, scores

    maker.update_running_seqs = track
    try:
        target, peer = [1200] * 33, [1300] * 62
        reference = await sample(1, target)
        for a, reverse in [(2, False), (4, True)]:
            jobs = [(a, target), (a + 1, peer)]
            if reverse:
                jobs.reverse()
            results = await asyncio.gather(*(sample(*job) for job in jobs))
            assert any(a in batch and a + 1 in batch for batch in batches)
            assert results[int(reverse)] == reference
    finally:
        maker.update_running_seqs = update


if __name__ == '__main__':
    import ray

    from lmdeploy import PytorchEngineConfig, pipeline
    from lmdeploy.messages import SpeculativeConfig

    path, depth = Path(sys.argv[1]), int(sys.argv[2])
    cfg = PytorchEngineConfig(tp=4, distributed_executor_backend='ray', dtype='bfloat16', model_format='fp8',
                              hf_overrides={'fp32_lm_head': True}, enable_batch_invariant=True,
                              enable_prefix_caching=False, max_batch_size=4, session_len=4096,
                              cache_max_entry_count=0.3, logprobs_mode='raw_logits')
    spec = SpeculativeConfig(method='qwen3_5_mtp', num_speculative_tokens=depth) if depth else None
    ray.init(address='local', num_gpus=4, num_cpus=12, include_dashboard=False, object_store_memory=768 * 1024**2)
    try:
        with pipeline(str(path), backend_config=cfg, speculative_config=spec) as pipe:
            engine = pipe.async_engine.engine
            assert engine.engine_config.enable_batch_invariant and engine.backend_config.enable_batch_invariant
            modes = ray.get([worker.__ray_call__.remote(worker_mode) for worker in engine.executor.workers])
            assert modes == [(True, True)] * 4
            pipe._run(coro=compare(engine)).result()
    finally:
        ray.shutdown()
