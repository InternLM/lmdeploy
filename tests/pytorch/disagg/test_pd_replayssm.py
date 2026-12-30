# Copyright (c) OpenMMLab. All rights reserved.
"""Exercise direct transfer between the model-owned ReplaySSM request slots."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch

from lmdeploy.pytorch.config import CacheConfig, SSMStateCapacity, StateCacheSpec
from lmdeploy.pytorch.configurations.glm5_next import configure_kda_replayssm
from lmdeploy.pytorch.consts import (
    GDN_CONV_STATE_CACHE_NAME,
    GDN_REPLAY_CHECKPOINT_CACHE_NAME,
    GDN_REPLAY_CURSOR_CACHE_NAME,
    GLM5_KDA_CONV_STATE,
    GLM5_KDA_RECURRENT_STATE,
    GLM5_KPOOL_TAIL_K_STATE,
    GLM5_KPOOL_TAIL_SCORE_STATE,
)
from lmdeploy.pytorch.disagg.config import EngineRole, MigrationBackend
from lmdeploy.pytorch.disagg.conn.protocol import MigrationProtocol, PDHandoff
from lmdeploy.pytorch.disagg.messages import MigrationExecutionBatch, PDReceiveRequest, PDTransferResult
from lmdeploy.pytorch.disagg.runtime import PDWorkerRuntime
from lmdeploy.pytorch.disagg.schema import validate_pd_peer
from lmdeploy.pytorch.engine.cache_engine.state import SSMStatePlan
from lmdeploy.pytorch.engine.executor import _validate_replayssm_preallocation


def _worker(role, replay=True, drafts=5, buffer_len=16):
    specs = [StateCacheSpec(GLM5_KDA_CONV_STATE, (2, 12, 3), torch.bfloat16),
             StateCacheSpec(GLM5_KDA_RECURRENT_STATE, (2, 1, 4, 4), torch.float32)]
    for name in (GLM5_KPOOL_TAIL_K_STATE, GLM5_KPOOL_TAIL_SCORE_STATE):
        specs.append(StateCacheSpec(name, (1, 5 + drafts, 4), torch.bfloat16,
                                    prefix_checkpoint=False, store_cacheable=False))
    model = SimpleNamespace(state_cache_specs=specs, dtype=torch.bfloat16,
                            hf_config=SimpleNamespace(to_dict=lambda: dict(model_type='glm5_next')))
    slots = 3 if role == EngineRole.Prefill else 5
    width = 1 if role == EngineRole.Prefill else drafts + 1
    cap = SSMStateCapacity(slots, width, runtime_is_auxiliary=replay)
    cache = CacheConfig(max_batches=slots - 1, block_size=64, num_gpu_blocks=32, num_cpu_blocks=0,
                        role=role, migration_backend=MigrationBackend.Mooncake, enable_replayssm=replay,
                        compact_state_capacity=cap)
    if replay:
        configure_kda_replayssm(model, [0, 2], 1, 4, 4, drafts, buffer_len)
    plan = SSMStatePlan(model.state_cache_specs, cap, for_pd=True)
    assert plan.get_nbytes() == SSMStatePlan(model.state_cache_specs, cap).get_nbytes()
    units, auxiliary = plan.allocate('cpu')
    named = {s.name: t for s, t in zip(plan.auxiliary_specs, auxiliary.tensor_views)}
    state = SimpleNamespace(compact_plan=plan, unit_allocation=units, auxiliary_allocation=auxiliary,
                            named_state_caches=named)
    target = SimpleNamespace(rank=0, tp_rank=0, cache_config=cache, gpu_allocation=SimpleNamespace(pools=()),
                             block_cache_plan=SimpleNamespace(kernel_blocks_per_logical_block=1, tensor_specs=()))
    runtime = PDWorkerRuntime(target, None, state, model, SimpleNamespace(attn_tp=1), None)
    runtime.local_endpoint = SimpleNamespace(version=2, cache_schema=runtime.schema, cache_pools=runtime.pool_infos)
    if replay:
        # No staging pool and no exposure of shared checkpoints or local history.
        assert len(auxiliary.pools) == 2
        assert len(runtime.pools) == 1 and runtime.pools[0] is auxiliary.pools[0]
        assert [info.group for info in runtime.pool_infos] == ['state']
    else:
        assert [info.group for info in runtime.pool_infos] == ['state', 'auxiliary']
    return runtime, state


@pytest.mark.parametrize('p_replay,d_replay', [(True, False), (False, True), (False, False), (True, True)])
def test_pd_peers_must_agree_on_replay(p_replay, d_replay):
    p, _ = _worker(EngineRole.Prefill, p_replay)
    d, _ = _worker(EngineRole.Decode, d_replay)
    if p_replay != d_replay:
        with pytest.raises(ValueError, match='matching model'):
            validate_pd_peer(d.local_endpoint, p.local_endpoint)
    else:
        validate_pd_peer(d.local_endpoint, p.local_endpoint)


def test_pd_rejects_mismatched_history_layout():
    p, _ = _worker(EngineRole.Prefill, buffer_len=32)
    d, _ = _worker(EngineRole.Decode)
    with pytest.raises(ValueError, match='matching model'):
        validate_pd_peer(d.local_endpoint, p.local_endpoint)


def _transfer(p, d, boundary, src=1, dst=3, src_aux=1, dst_aux=3):
    d.remote_endpoints['p'] = p.local_endpoint
    d.backend.p2p_migrate = AsyncMock(return_value=PDTransferResult(transfer_id='x', status='completed'))
    handoff = PDHandoff(transfer_id='x', engine_epoch='p', cache_schema=p.schema, prompt_digest='x',
                        prompt_token_count=boundary, valid_token_count=boundary, first_token_id=8, random_seed=42,
                        random_offset=boundary + 1, block_size=64, block_ids=list(range((boundary + 63) // 64)),
                        state_ids=[src], auxiliary_id=src_aux)
    # All full KV blocks may already be present on Decode. State must still transfer.
    receive = PDReceiveRequest(remote_engine_id='p', handoff=handoff, block_pairs=[],
                               state_id=dst, auxiliary_id=dst_aux)
    batch = MigrationExecutionBatch(protocol=MigrationProtocol.RDMA, receives=[receive])
    result, = asyncio.run(d.migrate(batch))
    return result


@pytest.mark.parametrize('drafts', [0, 5])
@pytest.mark.parametrize('boundary', [1, 9, 64, 65])
def test_replay_direct_prompt_transfer(drafts, boundary):
    p, source = _worker(EngineRole.Prefill, drafts=drafts)
    d, target = _worker(EngineRole.Decode, drafts=drafts)
    validate_pd_peer(d.local_endpoint, p.local_endpoint)
    for i, view in enumerate(source.named_state_caches.values()):
        view.fill_(i + 1)
    for pool in target.auxiliary_allocation.pools + target.unit_allocation.pools:
        pool.tensor.fill_(107)
    assert _transfer(p, d, boundary).status == 'completed'
    task, = d.backend.p2p_migrate.call_args.args[0].batch
    prompt = {GDN_CONV_STATE_CACHE_NAME, GDN_REPLAY_CHECKPOINT_CACHE_NAME,
              GLM5_KPOOL_TAIL_K_STATE, GLM5_KPOOL_TAIL_SCORE_STATE}
    size = sum(s.desc.aligned_size for s in source.compact_plan.auxiliary_specs if s.name in prompt)
    assert (task.mr_key, task.source_offset, task.target_offset, task.length) == (0, 3 * size, size, size)
    # Apply the actual Mooncake byte offsets. Model views must immediately see the received row.
    dst = d.pools[0].tensor.view(torch.uint8).flatten()
    src = p.pools[0].tensor.view(torch.uint8).flatten()
    dst[task.source_offset:task.source_offset + size].copy_(src[task.target_offset:task.target_offset + size])
    for name in prompt:
        axis = 0 if name in (GLM5_KPOOL_TAIL_K_STATE, GLM5_KPOOL_TAIL_SCORE_STATE) else 1
        assert torch.equal(target.named_state_caches[name].select(axis, 3),
                           source.named_state_caches[name].select(axis, 1))
    assert (d.pools[0].tensor[2] == 107).all()
    assert (target.auxiliary_allocation.pools[1].tensor == 107).all()
    assert (target.unit_allocation.pools[0].tensor == 107).all()
    assert target.named_state_caches[GDN_REPLAY_CURSOR_CACHE_NAME][3].all()


@pytest.mark.parametrize('change', [dict(src=2), dict(src=0, src_aux=0), dict(dst_aux=1), dict(dst=0, dst_aux=0),
                                    dict(dst=5, dst_aux=5), dict(src=3, src_aux=3)])
def test_replay_pd_rejects_invalid_slots_before_transfer(change):
    p, _ = _worker(EngineRole.Prefill)
    d, _ = _worker(EngineRole.Decode)
    assert _transfer(p, d, 64, **change).status == 'failed_drained'
    d.backend.p2p_migrate.assert_not_called()


@pytest.mark.parametrize('role', [EngineRole.Prefill, EngineRole.Decode])
def test_replay_pd_requires_mooncake(role):
    cache = CacheConfig(max_batches=1, block_size=64, num_cpu_blocks=0, num_gpu_blocks=32,
                        role=role, enable_replayssm=True, migration_backend=MigrationBackend.Mooncake)
    _validate_replayssm_preallocation(cache)
    cache.migration_backend = MigrationBackend.DLSlime
    with pytest.raises(ValueError, match='Mooncake'):
        _validate_replayssm_preallocation(cache)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is not available')
@pytest.mark.parametrize('received', [False, True])
def test_replay_resets_only_received_rows_before_forward(monkeypatch, received):
    from lmdeploy.pytorch.engine.cache_engine.state import StateCacheEngine
    from lmdeploy.pytorch.engine.cache_inputs import CacheCheckpointInputs
    from lmdeploy.pytorch.engine.model_agent import agent as agent_module

    runtime, _ = _worker(EngineRole.Decode)
    model = SimpleNamespace(state_cache_specs=[])
    configure_kda_replayssm(model, [0, 2], 1, 4, 4, 5, 16)
    cache = runtime.cache_config
    plan = SSMStatePlan.from_model_config(model, cache.compact_state_capacity, for_pd=True)
    state = StateCacheEngine(cache, model, compact_plan=plan)
    cursor = state.named_state_caches[GDN_REPLAY_CURSOR_CACHE_NAME]
    cursor.fill_(7)
    # A non-contiguous cursor view shares its stride with the per-request history.
    assert cursor.stride(0) > cursor.size(1)
    expected = cursor.clone()
    if received:
        expected[[1, 3]] = 0

    class Prepared(Exception):
        pass

    def prepared(inputs, delta):
        assert torch.equal(cursor, expected)
        raise Prepared

    dist = SimpleNamespace(dist_config=SimpleNamespace(attn_tp=1, dp=1))
    monkeypatch.setattr(agent_module, 'get_dist_manager', lambda: SimpleNamespace(current_context=lambda: dist))
    agent = SimpleNamespace(rank=0, state_cache_engine=state, kv_connector=None, _prepare_inputs_prefill=prepared)
    inputs = SimpleNamespace(is_dummy=False, is_decoding=received, state_offsets=torch.tensor([3, 1], device='cuda'),
                             ssm_state_meta=SimpleNamespace(runtime_is_auxiliary=True))
    carrier = CacheCheckpointInputs(ssm_state_access_id=1, pd_first_token_ids=(10, 11) if received else None)
    with pytest.raises(Prepared):
        asyncio.run(agent_module.BaseModelAgent._async_step(agent, inputs, cache_inputs=carrier))


@pytest.mark.parametrize('drafts', [0, 5])
def test_replay_without_kpool_only_registers_conv_and_recurrent(drafts):
    from lmdeploy.pytorch.configurations.qwen3_next import configure_gdn_replayssm

    model = SimpleNamespace()
    hf = SimpleNamespace(layer_types=['linear_attention', 'full_attention', 'linear_attention'],
                         linear_key_head_dim=4, linear_value_head_dim=4, linear_num_value_heads=2,
                         linear_num_key_heads=1, linear_conv_kernel_dim=4)
    configure_gdn_replayssm(model, hf, tp=1, activation_dtype=torch.bfloat16, ssm_dtype=torch.float32,
                            num_spec_tokens=drafts, enable_replayssm=True, replayssm_buffer_len=16)
    cap = SSMStateCapacity(3, 1, runtime_is_auxiliary=True)
    plan = SSMStatePlan(model.state_cache_specs, cap, for_pd=True)
    _, aux = plan.allocate('cpu')
    prompt_names = {s.name for s, view in zip(plan.auxiliary_specs, aux.tensor_views)
                    if view.untyped_storage().data_ptr() == aux.pools[0].tensor.data_ptr()}
    assert prompt_names == {GDN_CONV_STATE_CACHE_NAME, GDN_REPLAY_CHECKPOINT_CACHE_NAME}
    assert plan.get_nbytes() == SSMStatePlan(model.state_cache_specs, cap).get_nbytes()


@pytest.mark.parametrize('missing', [GDN_CONV_STATE_CACHE_NAME, GDN_REPLAY_CHECKPOINT_CACHE_NAME,
                                     GDN_REPLAY_CURSOR_CACHE_NAME, GLM5_KPOOL_TAIL_SCORE_STATE])
def test_replay_pd_rejects_incomplete_layout(missing):
    _, state = _worker(EngineRole.Prefill)
    from lmdeploy.pytorch.disagg.replay import split_replay_state

    specs = [s for s in state.compact_plan.auxiliary_specs if s.name != missing]
    with pytest.raises(ValueError, match='ReplaySSM PD requires'):
        split_replay_state(specs)
