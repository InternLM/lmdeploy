# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch

from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig, SSMStateCapacity
from lmdeploy.pytorch.disagg.conn.protocol import DistServeCachePoolInfo, MigrationProtocol, MigrationRequest, PDHandoff
from lmdeploy.pytorch.disagg.messages import MigrationExecutionBatch, PDReceiveRequest, PDTransferResult
from lmdeploy.pytorch.disagg.runtime import PDWorkerRuntime
from lmdeploy.pytorch.messages import SequenceMeta, UpdateTokenMode
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy


def scheduler():
    cache = CacheConfig(max_batches=1, block_size=4, num_gpu_blocks=8, num_cpu_blocks=0,
                        states_shapes=[((2,), torch.float32)], num_state_caches=2,
                        compact_state_capacity=SSMStateCapacity(2, 4, 0))
    return Scheduler(SchedulerConfig(max_batches=1, max_session_len=32), cache,
                     SequenceMeta(4, strategy=ARSequenceStrategy()))


def export(attn_tp):
    source = scheduler()
    seq = source.add_session(1).add_sequence(np.arange(8), preserve_cache=True)
    seq.pd_prompt_tokens = np.arange(8)
    source.block_manager.allocate(seq)
    source.state_manager.allocate(seq)
    seq.sampling_param.random_seed = 42
    seq.update_token_ids(np.array([8]), mode=UpdateTokenMode.PREFILL)
    owner = source.pd_coordinator
    bank = source.state_manager.bank_for(seq)
    return source, seq, owner, bank


@pytest.mark.parametrize('attn_tp', [1, 2])
def test_publish_rejects_missing_ranks_before_pinning(attn_tp):
    source, seq, owner, bank = export(attn_tp)
    for ids in [[], [bank.unit_ids[0]] * (attn_tp + 1)]:
        with pytest.raises(ValueError, match='one state ID per attention TP rank'):
            owner.publish(seq, 'schema', ids, attn_tp=attn_tp)
        assert not owner.exports and not bank.accesses
        assert owner.snapshot()['pinned_blocks'] == 0
    handoff = owner.publish(seq, 'schema', [bank.unit_ids[0]] * attn_tp, attn_tp=attn_tp)
    assert len(handoff.state_ids) == attn_tp and bank.accesses


@pytest.mark.parametrize('change', [dict(state_ids=[]), dict(state_ids=[1]), dict(state_ids=[1, 2, 3]),
                                  dict(auxiliary_id=None), dict(legacy_state_id=1)])
def test_receive_rejects_incomplete_state_before_claim_or_allocation(change):
    source, seq, owner, bank = export(2)
    handoff = owner.publish(seq, 'schema', [bank.unit_ids[0]] * 2, attn_tp=2).model_copy(update=change)
    target = scheduler()
    migration = MigrationRequest(protocol=MigrationProtocol.RDMA, remote_engine_id='p', remote_session_id=1,
                                 handoff=handoff)
    recv = target.add_session(2).add_sequence(np.arange(8), migration_request=migration)
    with pytest.raises(ValueError, match='one state ID per attention TP rank'):
        target.pd_coordinator.validate_receive(recv, 'schema', attn_tp=2)
    assert not target.pd_coordinator.receives and recv.num_blocks == 0
    assert recv.logical_state == -1 and not target.state_manager._accesses


@pytest.mark.parametrize('ids', [[], [1], [1, 2, 3], [1, 3]])
def test_worker_validates_all_rank_ids_before_native_submission(ids):
    runtime = PDWorkerRuntime.__new__(PDWorkerRuntime)
    runtime.attn_tp, runtime.tp_rank = 2, 1
    runtime.schema, runtime.pages_per_block = 'schema', 1
    runtime.cache_config = SimpleNamespace(block_size=4)
    runtime.pool_infos = tuple(DistServeCachePoolInfo(
        shape=(8, 16), dtype='torch.uint8', element_size=1, entry_axis=0, group=group)
        for group in ['target', 'state', 'auxiliary'])
    runtime.remote_endpoints = {'p': SimpleNamespace(cache_pools=runtime.pool_infos)}
    runtime.backend = SimpleNamespace(p2p_migrate=AsyncMock(
        return_value=PDTransferResult(transfer_id='x', status='completed')))
    handoff = PDHandoff(transfer_id='x', engine_epoch='p', cache_schema='schema', prompt_digest='x',
                        prompt_token_count=4, valid_token_count=4, first_token_id=8, random_seed=42,
                        random_offset=5, block_size=4, block_ids=[0], state_ids=ids, auxiliary_id=1)
    receive = PDReceiveRequest(remote_engine_id='p', handoff=handoff, block_pairs=[(0, 1)],
                               state_id=2, auxiliary_id=2)
    result, = asyncio.run(runtime.migrate(MigrationExecutionBatch(protocol=MigrationProtocol.RDMA, receives=[receive])))
    if len(ids) == 2:
        assert result.status == 'completed'
        state = runtime.backend.p2p_migrate.call_args.args[0].batch[1]
        assert (state.target_offset, state.source_offset, state.length) == (48, 32, 16)
    else:
        assert result.status == 'failed_drained'
        assert 'attention TP rank' in result.error
        runtime.backend.p2p_migrate.assert_not_called()
