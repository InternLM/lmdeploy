# Copyright (c) OpenMMLab. All rights reserved.
"""Replay the fixed EP packet that selects a DFlash2 target and draft execution
plan."""
import asyncio
import time

import torch
import torch.distributed as dist


class DPPlanGraph:
    """Graph the pinned host -> NCCL -> pinned host exchange for one AV step.

    The AV policy and the model inputs continue to use CPU metadata. Every EP participant, including a dummy rank, must
    enter the exchange exactly once.
    """

    def __init__(self, group, capacity: int):
        self._stream = torch.cuda.Stream()
        self._event = torch.cuda.Event()
        self._graph = torch.cuda.CUDAGraph()
        self._input = torch.zeros(1, capacity + 1, dtype=torch.int64, pin_memory=True)
        self._values = self._input.numpy()[0]
        self._output = torch.empty(dist.get_world_size(group), capacity + 1, dtype=torch.int64, pin_memory=True)

        def exchange():
            self._send.copy_(self._input, non_blocking=True)
            dist.all_gather_into_tensor(self._recv, self._send, group=group)
            self._output.copy_(self._recv, non_blocking=True)

        self._values[0] = dist.get_rank(group)
        self._stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._stream):
            self._send = torch.empty_like(self._input, device='cuda')
            self._recv = torch.empty_like(self._output, device='cuda')
            exchange()
            self._stream.synchronize()
            with torch.cuda.graph(self._graph, stream=self._stream):
                exchange()
            self._graph.replay()
            self._stream.synchronize()
            if self._output[:, 0].tolist() != list(range(dist.get_world_size(group))):
                raise RuntimeError('Invalid DP plan graph rank order.')

    def after_target(self):
        """Order the next exchange after the last EP kernel, even on dummy
        ranks.

        A rank without a pending AV host copy can run ahead of its target stream. Place this dependency before launching
        the local draft so that graph selection can still overlap the draft.
        """
        self._stream.wait_stream(torch.cuda.current_stream())

    async def gather(self, values: list[int]) -> torch.Tensor:
        # The agent runs one step at a time. No previous output view escapes
        # into request state, since DP resolution may mutate the gathered rows.
        # Publish the actual width even on overflow. A rank must never
        # leave its peers waiting in the collective on a schema mismatch.
        width = len(values)
        self._values[0] = width
        if width < len(self._values):
            self._values[1:width + 1] = values
        with torch.cuda.stream(self._stream):
            self._graph.replay()
            self._event.record()
        # Yield to other tasks while waiting for the last EP peer. A 1 ms
        # timer can dominate the exchange when arrivals differ by a few
        # hundred microseconds. Resume timed waiting on longer stalls.
        deadline = time.perf_counter() + 0.003
        while not self._event.query():
            await asyncio.sleep(0 if time.perf_counter() < deadline else 0.001)
        widths = self._output[:, 0].tolist()
        if width >= len(self._values) or any(n != width for n in widths):
            raise RuntimeError(f'Inconsistent or oversized DP plan packets: {widths}')
        return self._output[:, 1:width + 1].clone()
