# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import weakref
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.model_agent.agent import BaseModelAgent, SleepWakeupState
from lmdeploy.pytorch.engine.model_agent.inputs_maker import DPForwardInputsMaker
from lmdeploy.pytorch.strategies.ar.model_inputs import ARModelInputsStrategy
from lmdeploy.pytorch.strategies.ar_spec.model_inputs import ARSpecModelInputsStrategy
from lmdeploy.pytorch.strategies.dllm.model_inputs import DLLMModelInputsStrategy


@pytest.fixture
def maker(monkeypatch):
    agent = BaseModelAgent.__new__(BaseModelAgent)
    agent.state = SleepWakeupState()
    agent.device = 'cpu'
    agent.spec_agent = Mock()
    agent.spec_agent.is_enabled.return_value = True
    agent.inputs_strategy = ARSpecModelInputsStrategy(3)
    agent.set_model_config(SimpleNamespace(states_shapes=[(1,)], use_mrope=True, vocab_size=16))
    agent.cache_config = SimpleNamespace(role=EngineRole.Hybrid, max_batches=8, kv_transfer_config=None)
    agent.dist_config = SimpleNamespace(enable_microbatch=False, dp=2, attn_tp=1)
    agent.dist_ctx = SimpleNamespace(dist_config=agent.dist_config, attn_tp_group=None)
    agent._pre_in_que = asyncio.Queue()
    agent._in_que = asyncio.Queue()
    monkeypatch.setattr(torch.cuda, 'Event', Mock())
    maker = DPForwardInputsMaker(agent)
    yield maker
    maker.close()


@pytest.mark.parametrize('strategy',
                         [ARModelInputsStrategy(), ARSpecModelInputsStrategy(3), DLLMModelInputsStrategy(4)])
def test_dummy_reuses_storage_and_isolates_step_state(maker, strategy):
    maker.model_agent.make_dummy_meta.compact_bank_width = 4
    maker.inputs_strategy = Mock(wraps=strategy)
    first = maker._make_dummy_forward_inputs()
    inputs = first['inputs']
    inputs.dp_meta = object()
    inputs.model_metas = [{'step': 1}]
    inputs.enable_microbatch = True
    extra = first['extra_inputs']
    if extra is not None:
        extra.target_logits = torch.zeros(1)
    first.update(kv_connector_metadata='connector')
    first.pop('return_logits')

    second = maker._make_dummy_forward_inputs()
    assert set(second) == {'inputs', 'extra_inputs', 'return_logits'}
    other = second['inputs']
    assert other is not inputs
    assert other.dp_meta is None and other.model_metas is None and not other.enable_microbatch
    for name, value in vars(inputs).items():
        if isinstance(value, torch.Tensor):
            assert getattr(other, name) is value
    assert other.ssm_state_meta is inputs.ssm_state_meta
    if extra is not None:
        assert second['extra_inputs'] is not extra
        assert second['extra_inputs'].target_logits is None
        assert second['extra_inputs'].output_draft_token_ids is extra.output_draft_token_ids
    else:
        assert second['extra_inputs'] is None
    maker.inputs_strategy.make_dummy.assert_called_once()
    maker.inputs_strategy.make_dummy_extra_inputs.assert_called_once()


def test_dummy_cache_keys_and_in_place_layout_change(maker):
    agent = maker.model_agent
    maker.inputs_strategy = Mock(wraps=agent.inputs_strategy)

    def check_miss(count):
        result = maker._make_dummy_forward_inputs()
        assert maker._make_dummy_forward_inputs()['inputs'].input_ids is result['inputs'].input_ids
        assert maker.inputs_strategy.make_dummy.call_count == count
        assert maker.inputs_strategy.make_dummy_extra_inputs.call_count == count
        return result

    assert check_miss(1)['inputs'].seq_length.numel() == 1
    agent.dist_config.enable_microbatch = True
    assert check_miss(2)['inputs'].seq_length.numel() == 2
    agent.cache_config.role = EngineRole.Prefill
    assert not check_miss(3)['inputs'].is_decoding
    agent.spec_agent.is_enabled.return_value = False
    assert not check_miss(4)['return_logits']
    agent.make_dummy_meta = replace(agent.make_dummy_meta)
    assert check_miss(5)['inputs'].ssm_state_meta is None
    agent.make_dummy_meta.compact_bank_width = 4
    assert check_miss(6)['inputs'].ssm_state_meta is not None
    agent.make_dummy_meta.compact_auxiliary_runtime = True
    check_miss(7)
    agent.make_dummy_meta.use_mrope = False
    assert check_miss(8)['inputs'].mrope_pos_ids is None


def test_dummy_uses_replaced_cache_config(maker):
    agent = maker.model_agent
    agent.memdecode_agent = None
    agent.dist_config.enable_microbatch = True
    inputs = maker._make_dummy_forward_inputs()['inputs']
    assert inputs.is_decoding and inputs.seq_length.numel() == 2
    agent.set_cache_config(SimpleNamespace(role=EngineRole.Prefill, max_batches=1, kv_transfer_config=None))
    assert not maker._dummy_cache
    inputs = maker._make_dummy_forward_inputs()['inputs']
    assert not inputs.is_decoding and inputs.seq_length.numel() == 1


@pytest.mark.parametrize('action', ['reset', 'clear', 'close'])
def test_idle_preprocess_releases_connector_dummy(maker, action, monkeypatch):
    from contextlib import nullcontext

    class HostPayload:
        def to_device(self, device, non_blocking):
            return self

    agent = maker.model_agent
    agent.out_stream = object()
    agent.strategy_factory = Mock()
    monkeypatch.setattr(torch.cuda, 'stream', nullcontext)

    async def run():
        task = asyncio.create_task(agent._async_loop_inputs_preprocess())
        try:
            agent.set_forward_inputs(dict(inputs=None, delta=None, kv_connector_metadata='poll',
                                          cache_inputs=HostPayload()))
            queued = await asyncio.wait_for(agent._in_que.get(), timeout=1)
            agent._in_que.put_nowait(queued)
            forward = await maker.get()
            assert forward['kv_connector_metadata'] == 'poll'
            assert forward is not queued and queued['inputs'] is None
            host = weakref.ref(queued['cache_inputs'])
            refs = [weakref.ref(forward['inputs'].input_ids),
                    weakref.ref(forward['extra_inputs'].output_draft_token_ids)]
            del queued, forward
            assert host() is None
            assert all(ref() is not None for ref in refs)
            if action == 'reset':
                agent.reset_runtime_state()
            elif action == 'clear':
                maker.clear_dummy_cache()
            else:
                maker.close()
            assert_released(refs)
            assert not task.done()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize('action', ['sleep', 'flag', 'wakeup', 'reset', 'replace', 'close'])
def test_dummy_cache_releases_tensors(maker, action, monkeypatch):
    agent = maker.model_agent
    agent.memdecode_agent = None
    agent.strategy_factory = Mock()
    forward = maker._make_dummy_forward_inputs()
    refs = [weakref.ref(forward['inputs'].input_ids), weakref.ref(forward['extra_inputs'].output_draft_token_ids)]
    del forward
    assert all(ref() is not None for ref in refs)
    if action == 'sleep':
        agent.state.to_sleep.set()
        agent.patched_model = Mock()
        agent.spec_agent.get_model.return_value = None
        for method in ('shutdown_kv_connector', '_close_pd_runtime', '_advance_rl_store_weight_version',
                       'reset_graph_runner', '_notify_input_ready'):
            setattr(agent, method, Mock())
        monkeypatch.setattr(torch.cuda, 'synchronize', Mock())
        monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: assert_released(refs))
        asyncio.run(agent.sleep())
    elif action == 'flag':
        agent.state.is_sleeping = True
        sleeping = maker._make_dummy_forward_inputs()
        assert not maker._dummy_cache
        agent.state.is_sleeping = False
        assert maker._make_dummy_forward_inputs()['inputs'].input_ids is not sleeping['inputs'].input_ids
    elif action == 'wakeup':
        agent.patched_model = Mock()
        agent.build_cache_engine = Mock()
        agent.warmup = Mock()
        agent.wakeup(['kv_cache'])
    elif action == 'reset':
        agent.reset_runtime_state()
    elif action == 'replace':
        agent.set_model_config(agent.model_config)
    else:
        maker.close()
    assert_released(refs)


def assert_released(refs):
    assert all(ref() is None for ref in refs)
