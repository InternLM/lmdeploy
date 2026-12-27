# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
import io
import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lmdeploy.pytorch.engine import engine_loop
from lmdeploy.pytorch.engine.engine_loop import EngineLoop
from lmdeploy.utils import FilterDuplicateWarning


@pytest.mark.parametrize('slots,runtime,units,blocks,pressure', [
    (0, 0, 24, 100, 'state_slots_exhausted'),
    (2, 0, 0, 100, 'state_pool_exhausted'),
    (None, None, None, 0, 'kv_blocks_exhausted'),
    (2, 2, 24, 1, 'admission_blocked'),
])
def test_stall_warning_waits_throttles_and_resets_on_model_progress(
        monkeypatch, slots, runtime, units, blocks, pressure):
    clock = [0.0]
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    duplicate_filter = FilterDuplicateWarning()
    handler.addFilter(duplicate_filter)
    log = Mock(wraps=logging.Logger('prefill-stall-test', logging.DEBUG))
    log.addHandler(handler)
    monkeypatch.setattr(engine_loop, 'logger', log)
    monkeypatch.setattr(engine_loop.time, 'monotonic', lambda: clock[0])

    async def timeout(awaitable, *, timeout):
        awaitable.close()
        raise asyncio.TimeoutError

    monkeypatch.setattr(engine_loop.asyncio, 'wait_for', timeout)
    loop = EngineLoop.__new__(EngineLoop)
    loop._prefill_stall = None
    loop.has_runable_event = SimpleNamespace(has_unfinished=lambda: True)
    loop.scheduler = SimpleNamespace(
        last_schedule_had_pending_lookup=False, is_ssm=slots is not None,
        state_manager=SimpleNamespace(get_num_free_runtime_slots=lambda: slots,
                                      get_num_free_runtime=lambda: runtime, get_num_free=lambda: units),
        pd_coordinator=SimpleNamespace(exports={i: None for i in range(17)}, exports_released=asyncio.Event()),
        block_manager=SimpleNamespace(get_num_free_gpu_blocks=lambda: blocks),
        num_waiting=lambda: 16, num_ready=lambda: 0, num_remote_loading=lambda: 0,
        num_running=lambda: 0, migration_waiting=[], schedule_metrics=SimpleNamespace(cache_usage=0.001),
        update_connector_output=lambda output: None, release_completed_prefill_reservations=lambda running: None)
    loop._make_infer_outputs = lambda *args, **kwargs: {}

    async def attempt(at):
        clock[0] = at
        await loop._wait_for_schedulable_prefill()

    async def run():
        for at in (0, 0.1, 1, 4.99):
            await attempt(at)
        assert [call.args[0] for call in log.log.call_args_list] == [logging.DEBUG]
        await attempt(5)
        message = log.log.call_args.args[1] % log.log.call_args.args[2:]
        assert f'pressure={pressure} stalled_s=5.000' in message
        assert f'pd_exports=17 free_state_slots={slots}' in message
        assert 'gpu_cache_usage=0.1%' in message
        # Connector-only polls do not hide a sustained stall.
        loop._finish_forward_output(SimpleNamespace(kv_connector_output=None, next_token_ids=None), [], None, None)
        await attempt(34.99)
        assert log.log.call_count == 2
        await attempt(35)
        assert log.log.call_count == 3
        assert log.log.call_args.args[0] == logging.WARNING
        loop._finish_forward_output(SimpleNamespace(kv_connector_output=None, next_token_ids=[1]), [], None, None)
        await attempt(36)
        assert log.log.call_args.args[0] == logging.DEBUG
        await attempt(40.99)
        assert log.log.call_count == 4
        # Idle time must not carry over into the next burst's stall age.
        loop.has_runable_event.has_unfinished = lambda: False
        await attempt(100)
        loop.has_runable_event.has_unfinished = lambda: True
        await attempt(200)
        assert log.log.call_args.args[0] == logging.DEBUG
        assert loop._prefill_stall == (200, 205)
        await attempt(205)
        assert log.log.call_args.args[0] == logging.WARNING
        # Exercise the production filter too: lazy logging shares the same
        # message template across all warnings, despite different durations.
        assert len(output.getvalue().splitlines()) == log.log.call_count == 6
        assert not duplicate_filter.seen
        log.warning('ordinary warning')
        log.warning('ordinary warning')
        assert len(output.getvalue().splitlines()) == 7
        assert duplicate_filter.seen == {'ordinary warning'}

    asyncio.run(run())
