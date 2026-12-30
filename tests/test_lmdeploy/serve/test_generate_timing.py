# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from types import SimpleNamespace

import pytest
import torch
from fastapi import APIRouter

from lmdeploy.messages import PytorchEngineConfig, RequestMetrics, request_timing
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.engine_loop import EngineLoop, EngineLoopConfig
from lmdeploy.pytorch.engine.model_agent import BatchedOutputs
from lmdeploy.pytorch.messages import MessageStatus
from lmdeploy.serve.openai.endpoints.generate import register
from lmdeploy.serve.openai.protocol import GenerateReqInput
from lmdeploy.trace import PrefillMetrics


class _SessionManager:

    def has(self, session_id):
        return False

    def get(self, *args, **kwargs):
        raise AssertionError('unexpected session lookup')

    def remove(self, session):
        pass


class _ServerContext:

    def __init__(self, engine):
        self.async_engine = engine
        self.default_gen_config = {}

    @property
    def engine_config(self):
        return self.async_engine.backend_config

    @property
    def session_manager(self):
        return self.async_engine.session_mgr

    def create_session(self, session_id):
        return SimpleNamespace()


class _RawRequest:

    async def is_disconnected(self):
        return False


class _TimingEngine:

    def __init__(self, timing):
        self.backend_config = PytorchEngineConfig(logprobs_mode='raw_logprobs', role=EngineRole.Hybrid)
        self.session_mgr = _SessionManager()
        self.timing = timing

    async def preprocess(self, **kwargs):
        return SimpleNamespace(input_token_len=2)

    async def generate(self, prepared_request, stream_response=True):
        yield SimpleNamespace(response='a', token_ids=[7], logprobs=[{7: -0.5}], routed_experts=None,
                              finish_reason=None, input_token_len=2, generate_token_len=1, timing=None)
        yield SimpleNamespace(response='b', token_ids=[8], logprobs=[{8: -0.25}], routed_experts=None,
                              finish_reason='length', input_token_len=2, generate_token_len=2,
                              timing=self.timing)


def _generate():
    router = APIRouter()
    engine = _TimingEngine(TIMING)
    register(router, _ServerContext(engine))
    for route in router.routes:
        if getattr(route, 'path', None) == '/generate':
            return route.endpoint
    raise AssertionError('/generate route not registered')


TIMING = {
    'queue_s': 0.5,
    'prefill_s': 1.0,
    'decode_s': 0.25,
    'tpot_s': 0.25,
    'lookup_s': 0.0,
    'kv_load_s': 0.0,
    'generated_tokens': 2,
    'cached_tokens': 0,
    'prefill': None,
}


def _prefill_summary():
    return PrefillMetrics(chunk_count=1, computed_tokens=4, computed_input_tokens=4, recomputed_tokens=0,
                          min_chunk_tokens=4, max_chunk_tokens=4, local_cached_tokens=0,
                          external_cached_tokens=0, inter_chunk_wait_seconds=0.0,
                          max_inter_chunk_wait_seconds=0.0, preemption_wait_seconds=0.0,
                          preemption_count=0, reschedule_count=0)


def test_request_timing_summarizes_events_and_tokens():
    metrics = RequestMetrics(token_timestamp=110.0, first_token_timestamp=101.0, cached_tokens=3,
                             engine_events=[
                                 SimpleNamespace(type=SimpleNamespace(name='QUEUED'), timestamp=100.0),
                                 SimpleNamespace(type=SimpleNamespace(name='KV_LOOKUP_STARTED'), timestamp=100.2),
                                 SimpleNamespace(type=SimpleNamespace(name='KV_LOOKUP_FINISHED'), timestamp=100.5),
                                 SimpleNamespace(type=SimpleNamespace(name='KV_LOAD_STARTED'), timestamp=100.6),
                                 SimpleNamespace(type=SimpleNamespace(name='KV_LOAD_FINISHED'), timestamp=100.9),
                                 SimpleNamespace(type=SimpleNamespace(name='SCHEDULED'), timestamp=100.8),
                             ])
    metrics.prefill = _prefill_summary()
    timing = request_timing(metrics, 4)
    assert timing['queue_s'] == pytest.approx(0.8)
    assert timing['prefill_s'] == pytest.approx(0.2)
    assert timing['decode_s'] == pytest.approx(9.0)
    assert timing['tpot_s'] == pytest.approx(3.0)
    assert abs(timing['lookup_s'] - 0.3) < 1e-9
    assert abs(timing['kv_load_s'] - 0.3) < 1e-9
    assert timing['generated_tokens'] == 4
    assert timing['cached_tokens'] == 3
    assert timing['prefill']['computed_tokens'] == 4
    assert request_timing(None, 1) is None


def test_engine_loop_records_first_token_without_tracing(monkeypatch):
    monkeypatch.setattr('lmdeploy.pytorch.engine.engine_loop.TRACE_ENABLED', False)
    seq = SimpleNamespace(status=MessageStatus.RUNNING, num_token_ids=1, generated_ids=[1], session_id=7,
                          input_start_pos=0, input_end_pos=96, cached_tokens=0, remote_prefill_cached_tokens=None,
                          resp=SimpleNamespace(_input_logprobs=None, data=None, first_token_timestamp=0,
                                               prefill_summary=None),
                          resp_cache=False, sampling_param=SimpleNamespace(num_logprobs=0), routed_experts=None,
                          return_ce_loss=False, return_logits=False, prefill_trace=None,
                          engine_events=[
                              SimpleNamespace(type=SimpleNamespace(name='QUEUED'), timestamp=8.0),
                              SimpleNamespace(type=SimpleNamespace(name='SCHEDULED'), timestamp=9.0),
                          ])
    loop = EngineLoop.__new__(EngineLoop)
    loop.config = EngineLoopConfig(role=EngineRole.Hybrid)
    loop.seq_strategy = SimpleNamespace(update_running=lambda **kwargs: None)
    loop.scheduler = SimpleNamespace(cache_routed_experts=lambda seqs: None)
    for stamp, terminal in [(10.0, False), (11.0, False), (12.0, True)]:
        native_output = BatchedOutputs(next_token_ids=torch.tensor([1]), stopped=torch.tensor([terminal]),
                                       new_token_timestamp=stamp)
        output = loop._make_infer_outputs(native_output, [seq], None, None)[7]
    timing = request_timing(output.req_metrics, 3)
    assert output.req_metrics.first_token_timestamp == 10.0
    assert timing['queue_s'] == pytest.approx(1.0)
    assert timing['prefill_s'] == pytest.approx(1.0)
    assert timing['decode_s'] == pytest.approx(2.0)
    assert timing['tpot_s'] == pytest.approx(1.0)


def test_generate_stream_puts_timing_only_on_the_final_chunk_when_requested():
    generate = _generate()
    request = GenerateReqInput(input_ids=[1, 2], max_tokens=2, return_logprob=True, stream=True,
                               return_timing=True)
    result = asyncio.run(generate(request, raw_request=_RawRequest()))

    async def frames():
        return ''.join([chunk async for chunk in result.body_iterator])

    import json
    lines = [line[len('data: '):] for line in asyncio.run(frames()).splitlines() if line.startswith('data: ')]
    payloads = [json.loads(line) for line in lines if line != '[DONE]']
    assert payloads[0]['meta_info'].get('timing') is None
    assert payloads[-1]['meta_info']['timing'] == TIMING


def test_generate_stream_omits_timing_by_default():
    generate = _generate()
    request = GenerateReqInput(input_ids=[1, 2], max_tokens=2, return_logprob=True, stream=True)
    result = asyncio.run(generate(request, raw_request=_RawRequest()))

    async def frames():
        return ''.join([chunk async for chunk in result.body_iterator])

    import json
    lines = [line[len('data: '):] for line in asyncio.run(frames()).splitlines() if line.startswith('data: ')]
    payloads = [json.loads(line) for line in lines if line != '[DONE]']
    assert payloads[-1]['meta_info'].get('timing') is None


def test_generate_non_stream_returns_timing_when_requested():
    generate = _generate()
    request = GenerateReqInput(input_ids=[1, 2], max_tokens=2, return_logprob=True, return_timing=True)
    import json
    result = json.loads(asyncio.run(generate(request, raw_request=_RawRequest())).body)
    assert result['meta_info']['timing'] == TIMING
