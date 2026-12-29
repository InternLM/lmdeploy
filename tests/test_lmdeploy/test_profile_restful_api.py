# Copyright (c) OpenMMLab. All rights reserved.
import asyncio

import pytest

from benchmark import profile_restful_api as profiler


@pytest.mark.parametrize(('count', 'rate', 'expected'), [
    (0, 2.0, []),
    (1, 2.0, ['0']),
    (3, 2.0, ['0', 0.5, '1', 0.5, '2']),
    (3, float('inf'), ['0', '1', '2']),
])
def test_request_spacing(monkeypatch: pytest.MonkeyPatch, count: int, rate: float, expected: list[str | float]) -> None:
    events: list[str | float] = []
    requests = [profiler.DatasetRow(prompt=str(i), prompt_len=1, output_len=1) for i in range(count)]

    async def record_sleep(delay: float) -> None:
        events.append(delay)

    async def consume() -> None:
        async for row in profiler.get_request(requests, rate):
            events.append(row.prompt)

    monkeypatch.setattr(profiler.np.random, 'exponential', lambda scale: scale)
    monkeypatch.setattr(profiler.asyncio, 'sleep', record_sleep)
    asyncio.run(consume())
    assert events == expected
