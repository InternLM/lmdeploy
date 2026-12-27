# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lmdeploy.pytorch.config import CacheConfig, SchedulerConfig
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig
from lmdeploy.pytorch.messages import MessageStatus, SequenceMeta
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.engine import AREngineStrategy
from lmdeploy.pytorch.strategies.ar.model_agent import ARModelAgentStrategy
from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy


@pytest.fixture
def make_maker(request):
    """Use real scheduling and paged KV accounting with a CPU-only executor."""
    def make(**kwargs):
        cache = CacheConfig(max_batches=4, block_size=16, num_cpu_blocks=0, num_gpu_blocks=64,
                            max_prefill_token_num=32)
        sched = SchedulerConfig(max_batches=cache.max_batches, max_session_len=512)
        scheduler = Scheduler(sched, cache, seq_meta=SequenceMeta(cache.block_size, strategy=ARSequenceStrategy()))
        request.addfinalizer(scheduler.shutdown)
        config = InputsMakerConfig(max_batches=cache.max_batches, max_prefill_token_num=cache.max_prefill_token_num,
                                   role=EngineRole.Hybrid, block_size=cache.block_size,
                                   kernel_block_size=cache.block_size,
                                   window_size=-1, enable_prefix_caching=False, prefix_cache_decode_state_interval=0,
                                   dp=8, **kwargs)
        return InputsMakerAsync(SimpleNamespace(device_type='cpu', forward_async=AsyncMock()), scheduler,
                                scheduler.state_checkpoints, SimpleNamespace(num_adapters=lambda: 0),
                                AREngineStrategy(sched, cache), ARSamplingStrategy(0), ARModelAgentStrategy(), config)
    return make


def _submit(maker):
    payload, rows = asyncio.run(maker.send_next_inputs())
    maker.scheduler.activate_seqs(rows)
    maker.update_running_seqs(rows, payload['inputs'])
    return payload


def _start_decode(maker, count=1):
    for i in range(count):
        maker.scheduler.add_session(i).add_sequence([i])
    _submit(maker)
    assert len(maker.running_seqs) == count


def test_period_without_interleaving(make_maker):
    maker = make_maker(dp_prefill_period=4, interleaved_prefill_tokens=0)
    _start_decode(maker)
    maker.scheduler.add_session(1).add_sequence([1])
    maker.observe_dp_round(4)
    assert maker.busy_prefill_budget() is None
    for i in range(3):
        assert maker.protect_decode_turn()
        assert _submit(maker)['delta'] is not None
        assert (maker._next_dp_round, maker._deferred_prefill_rounds) == (6 + i, i + 1)
    assert not maker.protect_decode_turn()
    assert _submit(maker)['inputs'] is not None
    assert (maker._next_dp_round, maker._deferred_prefill_rounds) == (9, 0)

    # Above half capacity, the normal interval policy counts an aligned decode once.
    maker.scheduler.add_session(2).add_sequence([2])
    maker.observe_dp_round(11)
    assert _submit(maker)['delta'] is not None
    assert maker._decode_count == 1
    maker.running_seqs = [SimpleNamespace(status=MessageStatus.STOPPED)]
    assert not maker.protect_decode_turn()
