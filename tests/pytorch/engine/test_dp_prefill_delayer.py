# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from lmdeploy.cli.serve import SubCliServe
from lmdeploy.messages import PytorchEngineConfig
from lmdeploy.pytorch.config import CacheConfig, DistConfig, MiscConfig, ModelConfig, SchedulerConfig
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.executor import build_executor
from lmdeploy.pytorch.engine.inputs_maker import InputsMakerAsync, InputsMakerConfig
from lmdeploy.pytorch.messages import MessageStatus, SequenceMeta
from lmdeploy.pytorch.paging.scheduler import Scheduler
from lmdeploy.pytorch.strategies.ar.engine import AREngineStrategy
from lmdeploy.pytorch.strategies.ar.model_agent import ARModelAgentStrategy
from lmdeploy.pytorch.strategies.ar.sampling import ARSamplingStrategy
from lmdeploy.pytorch.strategies.ar.sequence import ARSequenceStrategy


def test_api_server_flags(monkeypatch):
    parser = argparse.ArgumentParser()
    monkeypatch.setattr(SubCliServe, 'subparsers', parser.add_subparsers())
    SubCliServe.add_parser_api_server()
    base = ['api_server', 'model', '--backend', 'pytorch', '--dp', '8', '--ep', '8', '--max-batch-size', '4']
    args = parser.parse_args(base)
    defaults = PytorchEngineConfig()
    assert args.enable_prefill_delayer is defaults.enable_prefill_delayer is False
    assert args.prefill_delayer_max_delay_passes == defaults.prefill_delayer_max_delay_passes == 6
    assert args.prefill_delayer_min_trigger_ranks is defaults.prefill_delayer_min_trigger_ranks is None
    assert args.prefill_delayer_token_usage_low_watermark is defaults.prefill_delayer_token_usage_low_watermark is None
    assert args.prefill_delayer_queue_min_ratio is defaults.prefill_delayer_queue_min_ratio is None

    launch = Mock()
    monkeypatch.setitem(sys.modules, 'lmdeploy.serve.openai.launch_server', SimpleNamespace(launch_server=launch))
    monkeypatch.setattr('lmdeploy.cli.serve.get_chat_template', lambda *args: None)
    args = parser.parse_args(base + [
        '--enable-prefill-delayer', '--prefill-delayer-max-delay-passes', '7',
        '--prefill-delayer-token-usage-low-watermark', '0.4', '--prefill-delayer-min-trigger-ranks', '2',
        '--prefill-delayer-queue-min-ratio', '0.5'])
    args.run(args)
    config = launch.call_args.kwargs['backend_config']
    assert config.enable_prefill_delayer is True
    assert config.prefill_delayer_max_delay_passes == 7
    assert config.prefill_delayer_token_usage_low_watermark == 0.4
    assert config.prefill_delayer_min_trigger_ranks == 2
    assert config.prefill_delayer_queue_min_ratio == 0.5


@pytest.mark.parametrize('field', ['prefill_delayer_max_delay_passes', 'prefill_delayer_min_trigger_ranks'])
@pytest.mark.parametrize('value', [0, -1, 1.5, True, False, '1'])
def test_invalid_integer(field, value):
    with pytest.raises(ValueError, match=field):
        PytorchEngineConfig(**{field: value})


@pytest.mark.parametrize('field', ['prefill_delayer_token_usage_low_watermark', 'prefill_delayer_queue_min_ratio'])
@pytest.mark.parametrize('value', [-0.1, 1.1, float('nan'), float('inf'), -float('inf'), True, False, '0.5'])
def test_invalid_fraction(field, value):
    with pytest.raises(ValueError, match=field):
        PytorchEngineConfig(**{field: value})


def test_delayer_boundaries():
    with pytest.raises(ValueError, match='prefill_delayer_queue_min_ratio'):
        PytorchEngineConfig(prefill_delayer_queue_min_ratio=0)
    with pytest.raises(ValueError, match='prefill_delayer_max_delay_passes'):
        PytorchEngineConfig(prefill_delayer_max_delay_passes=None)
    for low in (0.0, 1.0):
        PytorchEngineConfig(prefill_delayer_token_usage_low_watermark=low, prefill_delayer_queue_min_ratio=1,
                            prefill_delayer_max_delay_passes=1, prefill_delayer_min_trigger_ranks=1)


def test_executor_rejects_dllm_before_worker_launch(monkeypatch):
    monkeypatch.setattr(ModelConfig, 'from_pretrained', Mock(return_value=SimpleNamespace(model_paradigm='dllm')))
    monkeypatch.setattr('lmdeploy.pytorch.envs.interleaved_prefill_tokens', 0)
    cache = CacheConfig(max_batches=4, block_size=16, num_cpu_blocks=0, num_gpu_blocks=64)
    with pytest.raises(ValueError, match='enable_prefill_delayer'):
        build_executor('model', cache, None, DistConfig(dp=2, ep=2), MiscConfig(enable_prefill_delayer=True))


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
