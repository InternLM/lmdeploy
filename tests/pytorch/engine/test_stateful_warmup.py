# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch

from lmdeploy.pytorch.engine.model_agent.warmup import build_warmup_inputs
from lmdeploy.pytorch.model_inputs import StatefulWarmupPlan


def test_warmup_has_disjoint_pages_slots_and_consistent_continuation():
    plan = StatefulWarmupPlan(8, 64, 4)
    first = build_warmup_inputs(plan, 0, 64, 64, device='cpu')
    last = build_warmup_inputs(plan, 67, 1, 64, device='cpu')
    assert not first.is_dummy and not last.is_dummy
    assert not first.is_decoding and last.is_decoding
    assert first.block_offsets.unique().numel() == 16
    assert first.block_offsets.min() == 1
    assert torch.equal(first.block_offsets, last.block_offsets)
    assert first.sequence_info.state_ids == tuple(range(1, 9))
    assert last.sequence_info.history_lengths == (67,) * 8
    assert last.max_kv_seqlen == 68 and last.sum_kv_seqlen == 8 * 68
    assert first.input_ids.numel() == 512 and last.input_ids.numel() == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason='GPU cache ownership')
@pytest.mark.parametrize('fail', [False, True])
def test_stateful_warmup_keeps_live_cache_untouched(fail):
    from types import SimpleNamespace

    from lmdeploy.pytorch.config import CacheConfig, ModelConfig
    from lmdeploy.pytorch.engine.cache_engine import CacheEngine, StateCacheEngine
    from lmdeploy.pytorch.engine.cache_engine.plan import build_block_cache_plan
    from lmdeploy.pytorch.engine.model_agent.warmup import run_stateful_warmup

    # Exercise framework cache ownership without importing another test module.
    cfg = ModelConfig(hidden_size=16, num_layers=1, num_attention_heads=1,
                      num_key_value_heads=1, bos_token_id=0, eos_token_id=[1],
                      head_dim=16, k_head_dim=16, v_head_dim=16,
                      dtype=torch.bfloat16, states_shapes=[((2, 3), torch.float32)])
    cache_cfg = CacheConfig(2, 64, 0, 8, kernel_block_size=64, num_state_caches=4,
                           states_shapes=cfg.states_shapes)
    plan = build_block_cache_plan(cfg, cache_cfg, 1)
    live = CacheEngine(cache_cfg, block_cache_plan=plan)
    state = StateCacheEngine(cache_cfg, cfg)
    owners = (*live.gpu_allocation.pools, *state.allocation.pools)
    for pool in owners:
        pool.tensor.fill_(17)
    before = [pool.tensor.clone() for pool in owners]
    calls = []
    scratch_refs = []

    def forward(inputs, scratch, scratch_state):
        import weakref
        scratch_refs.extend(weakref.ref(owner) for owner in (scratch, scratch_state))
        assert scratch is not live and scratch_state is not state
        for pool in (*scratch.gpu_allocation.pools, *scratch_state.allocation.pools):
            pool.tensor.fill_(3)
        calls.append(inputs.sequence_info)
        if fail:
            raise RuntimeError('warmup failed')
        return dict(hidden_states=torch.zeros(1, inputs.input_ids.numel(), 16, device='cuda'))

    def run():
        run_stateful_warmup(SimpleNamespace(get_logits=lambda x: x), cfg, cache_cfg, plan,
                            [StatefulWarmupPlan(2, 64, 4)], forward, live.cache_stream)
    if fail:
        with pytest.raises(RuntimeError, match='warmup failed'):
            run()
    else:
        run()
        assert [info.history_lengths for info in calls] == [(0, 0), (64, 64), (65, 65), (66, 66), (67, 67)]
    assert all(torch.equal(pool.tensor, snapshot) for pool, snapshot in zip(owners, before))

    import gc
    gc.collect()
    assert all(ref() is None for ref in scratch_refs)


@pytest.mark.parametrize('stateful', [False, True])
def test_warmup_phases_and_retry_after_failure(monkeypatch, stateful):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from lmdeploy.pytorch import envs
    from lmdeploy.pytorch.disagg.config import EngineRole
    from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent

    monkeypatch.setattr(envs, 'skip_warmup', False)
    monkeypatch.setattr(torch.cuda, 'stream', lambda stream: nullcontext())
    calls = []
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.rank = 0
    agent.cache_engine = agent.state_cache_engine = None
    agent._stateful_warmup_done = False
    agent.cache_config = SimpleNamespace(max_batches=2, role=EngineRole.Hybrid)
    agent.dist_config = SimpleNamespace(world_size=1, dp=1)
    agent.model_config = SimpleNamespace()
    agent.stream = None
    agent.all_context = nullcontext
    agent._get_stateful_warmup_plans = lambda: (StatefulWarmupPlan(2, 64),) if stateful else ()
    agent._warmup_prefill = lambda: calls.append('prefill')
    agent.patched_model = SimpleNamespace(get_capture_batch_sizes=lambda: [])
    agent.spec_agent = SimpleNamespace(warmup=lambda *args: calls.append('draft'))

    def fail(plans):
        assert agent.cache_engine is None and agent.state_cache_engine is None
        raise RuntimeError('scratch failure')

    agent._warmup_stateful = fail
    if stateful:
        with pytest.raises(RuntimeError, match='must complete'):
            agent.warmup()
        with pytest.raises(RuntimeError, match='scratch failure'):
            agent.warmup(before_cache=True)
        assert not agent._stateful_warmup_done

    def succeed(plans):
        assert agent.cache_engine is None and agent.state_cache_engine is None
        calls.append('private')
    agent._warmup_stateful = succeed
    agent.warmup(before_cache=True)
    agent.cache_engine = agent.state_cache_engine = object()
    agent.warmup()
    assert calls == (['private', 'draft'] if stateful else ['prefill', 'draft'])
    if stateful:
        with pytest.raises(RuntimeError, match='must run before'):
            agent.warmup(before_cache=True)
