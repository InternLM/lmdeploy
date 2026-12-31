# Copyright (c) OpenMMLab. All rights reserved.
"""Speculative draft counters must be independent of response polling."""

import asyncio
import pickle
from types import SimpleNamespace

import pytest

from lmdeploy.messages import EngineOutput, RequestMetrics, ResponseType
from lmdeploy.metrics.stats import SpeculativeDecodingStats
from lmdeploy.pytorch.disagg.config import EngineRole
from lmdeploy.pytorch.engine.engine import InferOutput
from lmdeploy.pytorch.engine.engine_loop import EngineLoop
from lmdeploy.pytorch.engine.mp_engine.base_worker import EngineOutputGather
from lmdeploy.pytorch.engine.request import RequestManager, RequestSender, Response


def draft(ts, accepted, proposed=2, verified=None):
    info = dict(num_draft_tokens=proposed, num_accepted_tokens=accepted)
    if verified is not None:
        info['num_verified_tokens'] = verified
    return RequestMetrics(ts, spec_info=info, first_token_timestamp=1.)


def counts(*outputs):
    stats = SpeculativeDecodingStats(3)
    for output in outputs:
        stats.update_from_output(output)
    return (stats.num_drafts, stats.num_draft_tokens, stats.num_accepted_tokens,
            stats.num_draft_tokens_per_pos.tolist(), stats.num_accepted_tokens_per_pos.tolist())


def deliver(groups):
    """Each group is one queue drain.

    The reader only wakes after the last drain.
    """
    loop = EngineLoop.__new__(EngineLoop)
    loop.req_manager = RequestManager()
    response = Response(ResponseType.SUCCESS, 7, asyncio.Event())
    for group in groups:
        loop._send_resps([InferOutput(7, response, [1], req_metrics=m) for m in group])
    return EngineOutput(ResponseType.SUCCESS, [1], req_metrics=response.data['req_metrics'])


@pytest.mark.parametrize('reverse', [True, False])
def test_draft_counts_survive_both_coalescing_paths(reverse):
    rounds = [draft(1, 0 if reverse else 2), draft(2, 2 if reverse else 0)]
    separate = [EngineOutput(ResponseType.SUCCESS, [1], req_metrics=m) for m in rounds]
    expected = (2, 4, 2, [2, 2, 0], [1, 1, 0])
    assert counts(*separate) == expected
    assert counts(deliver([rounds])) == expected
    assert counts(deliver([[m] for m in rounds])) == expected
    gather = EngineOutputGather()
    for out in separate:
        gather.add(7, out)
    assert counts(gather.pop(7, separate[-1])) == expected
    assert all(m.spec_history is None for m in rounds)


def test_nested_merges_keep_verified_prefixes_and_empty_finish():
    gather = EngineOutputGather()
    for output in [deliver([[draft(1, 1, 3, 1), draft(2, 0, 3, 0)]]),
                   deliver([[draft(3, 2), draft(4, 1, 3)]])]:
        gather.add(7, output)
    end = EngineOutput(ResponseType.FINISH, [], req_metrics=RequestMetrics(5))
    gather.add(7, end)
    result = pickle.loads(pickle.dumps(gather.pop(7, end)))
    assert counts(result) == (4, 11, 4, [3, 2, 1], [3, 1, 0])
    assert result.req_metrics.token_timestamp == 4
    assert result.req_metrics.spec_history.num_spec_tokens == 3


def test_read_and_pd_media_replay_do_not_repeat_a_draft():
    loop = EngineLoop.__new__(EngineLoop)
    loop.req_manager = RequestManager()
    sender = RequestSender(7, loop.req_manager)
    response = Response(ResponseType.SUCCESS, 7, asyncio.Event())
    response.req_metrics = draft(1, 2)
    loop._send_resps([InferOutput(7, response, [1], req_metrics=response.req_metrics)])
    first = asyncio.run(sender.async_recv(response)).data['req_metrics']
    seq = SimpleNamespace(session_id=7, seq_id=1, resp=response, num_new_tokens=1, generated_ids=[1])
    loop.scheduler = SimpleNamespace(take_multimodal_requests=lambda: [seq])
    loop.config = SimpleNamespace(role=EngineRole.Decode)
    loop.resp_queue = asyncio.Queue()
    loop.has_runable_event = asyncio.Event()
    loop._request_pd_media_recompute()
    loop._send_resps([loop.resp_queue.get_nowait()[7]])
    media = response.data['req_metrics']
    assert media.token_timestamp == first.token_timestamp
    assert media.spec_info is media.spec_history is None
    loop._send_resps([InferOutput(7, response, [1, 2], req_metrics=draft(2, 0))])
    assert counts(EngineOutput(ResponseType.SUCCESS, [1], req_metrics=first),
                  EngineOutput(ResponseType.SUCCESS, [2], req_metrics=response.data['req_metrics'])) == (
                      2, 4, 2, [2, 2, 0], [1, 1, 0])
