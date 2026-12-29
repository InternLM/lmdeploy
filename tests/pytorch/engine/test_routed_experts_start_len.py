# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from pydantic import ValidationError

from lmdeploy.messages import GenerationConfig, ResponseType
from lmdeploy.pytorch.engine.engine_instance import EngineInstance
from lmdeploy.serve.core.generation_config import build_generation_config
from lmdeploy.serve.openai.protocol import ChatCompletionRequest, GenerateReqInput


@pytest.mark.parametrize('start', [0, 3, 8, 11])
@pytest.mark.parametrize('finish', [ResponseType.FINISH, ResponseType.CANCEL])
@pytest.mark.parametrize('transport, fmt', [
    ('inline', 'auto'), ('store_put', 'auto'), ('direct_transfer', 'auto'),
    ('store_put', 'ray'), ('direct_transfer', 'ray'),
    ('inline', 'base64'), ('store_put', 'base64'), ('direct_transfer', 'base64'),
])
def test_crop_only_returned_routes(start, finish, transport, fmt, monkeypatch):
    from lmdeploy.pytorch import envs

    monkeypatch.setattr(envs, 'r3_direct_transfer', transport == 'direct_transfer')
    routes = np.arange(44, dtype=np.uint16).reshape(11, 2, 2)
    original = routes.copy()
    resp = SimpleNamespace(type=finish, data={'routed_experts': routes})
    instance = SimpleNamespace(_enable_transfer_obj_ref=transport != 'inline')
    store = MagicMock(spec=['put', 'put_ref'])
    store.put.remote = AsyncMock(return_value='key')
    store.put_ref.remote = AsyncMock(return_value='key')
    with patch('lmdeploy.pytorch.engine.engine_instance._SHARED_STORE', store, create=True), \
            patch('ray.put') as put:
        out = asyncio.run(EngineInstance._get_extra_outputs(instance, resp, 12, start, fmt))
    if fmt == 'base64' or transport == 'inline':
        np.testing.assert_array_equal(out['routed_experts'], routes[start:])
        put.assert_not_called()
        store.put.remote.assert_not_called()
        store.put_ref.remote.assert_not_called()
    elif transport == 'direct_transfer':
        np.testing.assert_array_equal(put.call_args.args[0], routes[start:])
        store.put_ref.remote.assert_awaited_once_with((put.return_value, len(routes) - start),
                                                     nbytes=routes[start:].nbytes)
        assert out['routed_experts'] == 'key'
    elif transport == 'store_put':
        np.testing.assert_array_equal(store.put.remote.call_args.args[0], routes[start:])
        assert out['routed_experts'] == 'key'
    # Scheduler / BlockTrie full history is not mutated by the response slice.
    np.testing.assert_array_equal(resp.data['routed_experts'], original)


@pytest.mark.parametrize('kind', [ResponseType.SUCCESS, ResponseType.FINISH, ResponseType.CANCEL])
def test_missing_routes_are_not_fabricated(kind):
    resp = SimpleNamespace(type=kind, data={'routed_experts': None})
    assert asyncio.run(EngineInstance._get_extra_outputs(SimpleNamespace(), resp, 8, 5)) == {'routed_experts': None}


@pytest.mark.parametrize('bad', [-1, 1.5, True, '2'])
def test_python_config_rejects_invalid_start(bad):
    with pytest.raises(ValueError, match='routed_experts_start_len'):
        GenerationConfig(routed_experts_start_len=bad)


@pytest.mark.parametrize('request_type', [GenerateReqInput, ChatCompletionRequest])
@pytest.mark.parametrize('start', [0, 4])
def test_api_to_generation_config(request_type, start):
    request = request_type(model='test', messages=[], input_ids=list(range(8)), routed_experts_start_len=start)
    config = build_generation_config(request, {}, max_new_tokens=4)
    assert config.routed_experts_start_len == start


@pytest.mark.parametrize('request_type', [GenerateReqInput, ChatCompletionRequest])
@pytest.mark.parametrize('bad', [-1, 1.5, True, '2'])
def test_api_rejects_invalid_start(request_type, bad):
    with pytest.raises(ValidationError):
        request_type(model='test', messages=[], input_ids=[1, 2], routed_experts_start_len=bad)


def test_chat_extra_body_start():
    request = ChatCompletionRequest(model='test', messages=[], input_ids=[1, 2],
                                    extra_body={'routed_experts_start_len': 2})
    assert build_generation_config(request, {}, max_new_tokens=1).routed_experts_start_len == 2


def test_direct_engine_rejects_out_of_prompt_before_submission():
    instance = SimpleNamespace(max_input_len=32)
    iterator = EngineInstance.async_stream_infer(instance, 1, [1, 2],
                                                GenerationConfig(routed_experts_start_len=3))
    with pytest.raises(ValueError, match='prompt length'):
        asyncio.run(anext(iterator))


@pytest.mark.parametrize('speculative', [False, True])
def test_crop_after_valid_target_route_selection(speculative):
    from lmdeploy.pytorch.messages import HistoryRouterExperts, SchedulerSequence
    from lmdeploy.pytorch.strategies.ar_spec.sequence import SchedulerSequenceARSpec

    routes = np.arange(56, dtype=np.uint16).reshape(14, 2, 2)
    history = HistoryRouterExperts()
    history.append(routes)
    sequence = SimpleNamespace(return_routed_experts=True, all_routed_experts=history, num_valid_ids=9)
    sequence_type = SchedulerSequenceARSpec if speculative else SchedulerSequence
    target_routes = sequence_type.routed_experts.fget(sequence)
    assert len(target_routes) == 8  # Draft / unaccepted tail rows are already excluded.
    resp = SimpleNamespace(type=ResponseType.FINISH, data={'routed_experts': target_routes})
    instance = SimpleNamespace(_enable_transfer_obj_ref=False)
    out = asyncio.run(EngineInstance._get_extra_outputs(instance, resp, 9, 5))
    np.testing.assert_array_equal(out['routed_experts'], routes[5:8])
    np.testing.assert_array_equal(history.get_real(), routes)


@pytest.mark.parametrize('direct', [False, True])
def test_abandoned_registration_releases_only_its_key(monkeypatch, direct):
    from lmdeploy.pytorch.engine import engine_instance as module

    async def run():
        store = module.SharedStore()
        registered = asyncio.Event()
        resume = asyncio.Event()
        discarded = asyncio.Event()
        ref = MagicMock()
        ref.hex.return_value = 'key'

        async def register(*args, **kwargs):
            registered.set()
            await resume.wait()
            return store.put_ref((ref, 2), nbytes=16)

        def discard(key):
            store.discard(key)
            store.discard(key)
            discarded.set()

        actor = MagicMock()
        actor.put.remote = actor.put_ref.remote = register
        actor.discard.remote = discard
        monkeypatch.setattr(module, '_SHARED_STORE', actor)
        monkeypatch.setattr(module.envs, 'r3_direct_transfer', direct)
        resp = SimpleNamespace(type=ResponseType.FINISH, data={'routed_experts': np.zeros(2)})
        instance = SimpleNamespace(_enable_transfer_obj_ref=True)
        with patch('ray.put', return_value=ref):
            task = asyncio.create_task(EngineInstance._get_extra_outputs(instance, resp, 3))
            await asyncio.wait_for(registered.wait(), 3)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            resume.set()
            await asyncio.wait_for(discarded.wait(), 3)
        assert store.stats()['pending_keys'] == store.stats()['pending_bytes'] == 0

    asyncio.run(run())
