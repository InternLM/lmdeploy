# Copyright (c) OpenMMLab. All rights reserved.
"""Keep one accepted Prefill summary through response coalescing."""

import asyncio
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from lmdeploy.messages import EngineOutput, GenerationConfig, RequestMetrics, ResponseType
from lmdeploy.pytorch.engine.engine_instance import EngineInstance
from lmdeploy.pytorch.engine.engine_loop import EngineLoop
from lmdeploy.pytorch.engine.mp_engine.base_worker import EngineOutputGather, StreamMailbox
from lmdeploy.pytorch.engine.mp_engine.zmq_rpc import AsyncRPCServer
from lmdeploy.pytorch.engine.request import RequestType, Response
from lmdeploy.pytorch.messages import MessageStatus, SamplingParam
from lmdeploy.pytorch.trace import PrefillTrace
from lmdeploy.trace import PrefillMetrics


def summary():
    return PrefillMetrics(1, 96, 96, 0, 96, 96, 0, 0, 0.0, 0.0, 0.0, 0, 0)


def test_first_accepted_prefill_output_publishes_summary(monkeypatch):
    monkeypatch.setattr('lmdeploy.pytorch.engine.engine_loop.TRACE_ENABLED', True)
    loop = EngineLoop.__new__(EngineLoop)
    loop.seq_strategy = NS(update_running=lambda **kwargs: None)
    loop.scheduler = NS(cache_routed_experts=lambda running: None)
    loop.config = NS(num_speculative_tokens=None, enable_metrics=False)
    response = Response(ResponseType.SUCCESS, 7, asyncio.Event())
    trace = PrefillTrace(summary=summary())
    msg = NS(session_id=7, status=MessageStatus.RUNNING, num_token_ids=3, generated_ids=np.array([1]),
             resp=response, resp_cache=False, sampling_param=SamplingParam(max_new_tokens=8),
             cached_tokens=0, remote_prefill_cached_tokens=None, prefill_trace=trace, engine_events=[],
             routed_experts=None, return_ce_loss=False, return_logits=False)
    inputs = NS(is_decoding=False, logits_indices=None, is_chunk=False, is_last_chunk=True)
    batched = NS(logprobs=None, logits=None, all_routed_experts=None, ce_loss=None,
                 new_token_timestamp=10.0, stop_pos=torch.tensor([-1]), next_token_ids=torch.tensor([1]))

    output = loop._make_infer_outputs(batched, [msg], inputs, delta=None)[7]

    assert not output.finish
    assert response.prefill_summary == trace.summary
    assert trace.published
    assert output.req_metrics.prefill is None


def test_coalesced_response_delivers_summary_once():
    prefill = summary()
    response = Response(ResponseType.SUCCESS, 7, asyncio.Event(),
                        data={'token_ids': np.array([1]), 'req_metrics': RequestMetrics(10.0)},
                        prefill_summary=prefill)
    # The engine may overwrite the first SUCCESS before the API reads it.
    response.type = ResponseType.FINISH
    response.data = {'token_ids': np.array([1, 2]), 'req_metrics': RequestMetrics(11.0)}

    class Sender:
        sender_id = 7

        def send_async(self, kind, data):
            return NS(is_done=True) if kind == RequestType.ADD_SESSION else response

        async def async_recv(self, resp, wait_main=False):
            return resp

    instance = EngineInstance.__new__(EngineInstance)
    instance.req_sender = Sender()
    instance.engine = NS(req_manager=NS(senders={7: instance.req_sender}))
    instance.max_input_len = 100
    instance._enable_transfer_obj_ref = False

    async def consume():
        return [item async for item in instance.async_stream_infer(7, [0], gen_config=GenerationConfig())]

    outputs = asyncio.run(consume())
    assert len(outputs) == 1
    assert outputs[0].req_metrics.prefill == prefill
    assert response.prefill_summary is None


@pytest.mark.parametrize('last_status', [ResponseType.SUCCESS, ResponseType.FINISH])
def test_mp_coalescing_preserves_first_prefill_summary(last_status):
    server = AsyncRPCServer.__new__(AsyncRPCServer)
    server._engine_output_gather = EngineOutputGather()
    server.stream_output = {}
    server.stream_tasks = {}
    mailbox = StreamMailbox()
    server.stream_output[7] = mailbox
    first = EngineOutput(ResponseType.SUCCESS, [1], req_metrics=RequestMetrics(10.0))
    first.req_metrics.prefill = summary()
    last = EngineOutput(last_status, [2], req_metrics=RequestMetrics(12.0))
    server._engine_output_gather.add(7, first)
    mailbox.publish(first)
    server._engine_output_gather.add(7, last)
    mailbox.publish(last)
    mailbox.finish()

    polled = asyncio.run(server.get_stream_output(7))
    output = polled.output
    assert output.status == last_status
    assert output.token_ids == [1, 2]
    assert output.req_metrics.first_token_timestamp == 10.0
    assert output.req_metrics.token_timestamp == 12.0
    assert output.req_metrics.prefill == first.req_metrics.prefill
    assert 7 not in server._engine_output_gather._output
    assert 7 not in server.stream_output


@pytest.mark.parametrize('last_metrics', [RequestMetrics(12, first_token_timestamp=10), RequestMetrics(12), None])
def test_mp_empty_finish_keeps_last_nonempty_token_time(last_metrics):
    gather = EngineOutputGather()
    first = EngineOutput(ResponseType.SUCCESS, [1], req_metrics=RequestMetrics(10, first_token_timestamp=10))
    first.req_metrics.prefill = summary()
    first.req_metrics.spec_info = dict(num_draft_tokens=2, num_accepted_tokens=1)
    last = EngineOutput(ResponseType.SUCCESS, [2, 3], req_metrics=last_metrics)
    terminal = EngineOutput(ResponseType.FINISH, [], req_metrics=RequestMetrics(15))
    for out in (first, last, terminal):
        gather.add(7, out)
    result = gather.pop(7, terminal)
    assert result.status == ResponseType.FINISH
    assert result.token_ids == [1, 2, 3]
    assert result.req_metrics.first_token_timestamp == 10
    assert result.req_metrics.token_timestamp == (12 if last_metrics else 0)
    assert result.req_metrics.prefill == first.req_metrics.prefill
    assert result.req_metrics.spec_info is None
    if last_metrics:
        assert last_metrics.prefill is None


def test_mp_late_prefill_summary_does_not_advance_token_time():
    gather = EngineOutputGather()
    first = EngineOutput(ResponseType.SUCCESS, [1], req_metrics=RequestMetrics(10))
    terminal = EngineOutput(ResponseType.FINISH, [], req_metrics=RequestMetrics(15))
    terminal.req_metrics.prefill = summary()
    gather.add(7, first)
    gather.add(7, terminal)
    result = gather.pop(7, terminal)
    assert result.req_metrics.prefill == summary()
    assert result.req_metrics.token_timestamp == 10
    assert first.req_metrics.prefill is None


@pytest.mark.parametrize('first_timestamp', [0, 3])
def test_mp_merge_does_not_hide_a_reversed_first_boundary(first_timestamp):
    from lmdeploy.metrics.stats import IterationStats, RequestStats

    gather = EngineOutputGather()
    first = EngineOutput(ResponseType.SUCCESS, [1, 2],
                         req_metrics=RequestMetrics(2, first_token_timestamp=first_timestamp))
    last = EngineOutput(ResponseType.FINISH, [3], req_metrics=RequestMetrics(4, first_token_timestamp=3))
    gather.add(7, first)
    gather.add(7, last)
    req = RequestStats(arrival_time=.5)
    req.scheduled_time = 1
    IterationStats().update_from_output(gather.pop(7, last), req)
    assert req.first_token_time == 0 and req.invalid_token_time
    assert req.token_generation_interval is None
    assert req.inference_time_interval == 3
